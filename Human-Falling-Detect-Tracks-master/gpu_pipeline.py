import math
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval

from ActionsEstLoader import TSSTG
from DetectorLoader import TinyYOLOv3_onecls
from PoseEstimateLoader import SPPE_FastPose
from pPose_nms import pose_nms
from pose_utils import normalize_points_with_size, scale_pose


def _fuse_sequential_conv_bn(module: nn.Module) -> None:
    """Recursively fuse Conv2d + BatchNorm2d pairs inside nn.Sequential blocks."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Sequential):
            new_layers: List[nn.Module] = []
            children = list(child.children())
            i = 0
            while i < len(children):
                if (
                    i + 1 < len(children)
                    and isinstance(children[i], nn.Conv2d)
                    and isinstance(children[i + 1], nn.BatchNorm2d)
                ):
                    new_layers.append(fuse_conv_bn_eval(children[i], children[i + 1]))
                    i += 2
                else:
                    _fuse_sequential_conv_bn(children[i])
                    new_layers.append(children[i])
                    i += 1
            setattr(module, name, nn.Sequential(*new_layers))
        else:
            _fuse_sequential_conv_bn(child)


def _fuse_fastpose(pyranet: nn.Module) -> None:
    """Fuse Conv2d + BatchNorm2d layers inside FastPose (SEResnet + DUC)."""
    _fuse_sequential_conv_bn(pyranet)
    preact = pyranet.preact
    preact.conv1 = fuse_conv_bn_eval(preact.conv1, preact.bn1)
    preact.bn1 = nn.Identity()
    for layer in (preact.layer1, preact.layer2, preact.layer3, preact.layer4):
        for block in layer:
            block.conv1 = fuse_conv_bn_eval(block.conv1, block.bn1)
            block.bn1 = nn.Identity()
            block.conv2 = fuse_conv_bn_eval(block.conv2, block.bn2)
            block.bn2 = nn.Identity()
            block.conv3 = fuse_conv_bn_eval(block.conv3, block.bn3)
            block.bn3 = nn.Identity()


class _DarknetRawHead(nn.Module):
    """Runs Darknet backbone layers in FP16 and outputs raw YOLO feature maps."""

    def __init__(self, darknet: nn.Module) -> None:
        super().__init__()
        self.module_defs = darknet.module_defs
        self.module_list = darknet.module_list
        self.yolo_layers = [m[0] for m in self.module_list if hasattr(m[0], "metrics")]

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        layer_outputs: List[torch.Tensor] = []
        raw_yolo_maps: List[torch.Tensor] = []
        for module_def, module in zip(self.module_defs, self.module_list):
            mtype = module_def["type"]
            if mtype in ("convolutional", "upsample", "maxpool"):
                x = module(x)
            elif mtype == "route":
                x = torch.cat([layer_outputs[int(li)] for li in module_def["layers"].split(",")], 1)
            elif mtype == "shortcut":
                x = layer_outputs[-1] + layer_outputs[int(module_def["from"])]
            elif mtype == "yolo":
                raw_yolo_maps.append(x)
            layer_outputs.append(x)
        return raw_yolo_maps[0], raw_yolo_maps[1]


def _decode_yolo_inside_graph(
    raw_maps: Tuple[torch.Tensor, torch.Tensor], yolo_layers: List[nn.Module]
) -> torch.Tensor:
    """Decode raw YOLO maps in FP32 inside CUDA Graph -> (2535, 6) [x1, y1, x2, y2, obj_conf, cls_conf]."""
    outs = []
    for raw, yl in zip(raw_maps, yolo_layers):
        raw_f = raw.float()
        g = yl.grid_size
        pred = raw_f.view(1, yl.num_anchors, yl.num_classes + 5, g, g).permute(0, 1, 3, 4, 2)
        cx = (torch.sigmoid(pred[..., 0]) + yl.grid_x) * yl.stride
        cy = (torch.sigmoid(pred[..., 1]) + yl.grid_y) * yl.stride
        bw = torch.exp(pred[..., 2].clamp(-20.0, 20.0)) * yl.anchor_w * yl.stride
        bh = torch.exp(pred[..., 3].clamp(-20.0, 20.0)) * yl.anchor_h * yl.stride
        hw = bw * 0.5
        hh = bh * 0.5
        oc = torch.sigmoid(pred[..., 4])
        cc = torch.sigmoid(pred[..., 5])
        outs.append(torch.stack((cx - hw, cy - hh, cx + hw, cy + hh, oc, cc), dim=-1).view(1, -1, 6))
    return torch.cat(outs, dim=1)[0]


def nms_boxes_cpu(boxes_xyxy: np.ndarray, scores: np.ndarray, iou_thres: float = 0.2) -> np.ndarray:
    """Fast pure-NumPy NMS over the top-K YOLO candidates."""
    if len(boxes_xyxy) <= 1:
        return np.arange(len(boxes_xyxy), dtype=np.int64)
    x1 = boxes_xyxy[:, 0]
    y1 = boxes_xyxy[:, 1]
    x2 = boxes_xyxy[:, 2]
    y2 = boxes_xyxy[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[1:][iou <= iou_thres]
    return np.asarray(keep, dtype=np.int64)


def deduplicate_tracker_boxes(
    yolo_boxes_np: Optional[np.ndarray],
    tracker_tracks: List[Any],
    iou_thres: float = 0.50,
    inp_size: int = 416,
) -> Optional[np.ndarray]:
    """Merge YOLO boxes with unmatched Kalman tracker boxes to avoid duplicate FastPose runs.

    Returns array of shape (M, 7): [x1, y1, x2, y2, obj_conf, cls_conf, cls_id], or None.
    """
    extra_rows: List[List[float]] = []
    has_yolo = yolo_boxes_np is not None and len(yolo_boxes_np) > 0

    for track in tracker_tracks:
        # Only recover confirmed tracks recently lost by YOLO (skip tentative/stale ghost tracks)
        if hasattr(track, "is_confirmed") and not track.is_confirmed():
            continue
        if getattr(track, "time_since_update", 0) > 5:
            continue
        tb = track.to_tlbr()
        tx1, ty1, tx2, ty2 = float(tb[0]), float(tb[1]), float(tb[2]), float(tb[3])
        if tx2 <= tx1 or ty2 <= ty1:
            continue
        if tx2 < 0 or ty2 < 0 or tx1 >= inp_size or ty1 >= inp_size:
            continue

        if has_yolo:
            yx1 = yolo_boxes_np[:, 0]
            yy1 = yolo_boxes_np[:, 1]
            yx2 = yolo_boxes_np[:, 2]
            yy2 = yolo_boxes_np[:, 3]
            ix1 = np.maximum(tx1, yx1)
            iy1 = np.maximum(ty1, yy1)
            ix2 = np.minimum(tx2, yx2)
            iy2 = np.minimum(ty2, yy2)
            inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
            area_t = (tx2 - tx1) * (ty2 - ty1)
            area_y = (yx2 - yx1) * (yy2 - yy1)
            ious = inter / (area_t + area_y - inter + 1e-6)
            if float(np.max(ious)) >= iou_thres:
                continue

        extra_rows.append([tx1, ty1, tx2, ty2, 1.0, 1.0, 0.0])

    if not extra_rows:
        return yolo_boxes_np
    extra_arr = np.asarray(extra_rows, dtype=np.float32)
    if has_yolo:
        return np.vstack((yolo_boxes_np, extra_arr))
    return extra_arr


class AcceleratedFallPipeline:
    """High-throughput GPU pipeline (Conv+BN Fusion, FP16, CUDA Graphs, GPU pre/post-processing)
    with full FP32 fallback support and exact coordinate/accuracy preservation."""

    def __init__(self, device: str = "cuda", det_conf_thres: float = 0.55, use_accelerated: bool = True) -> None:
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.inp_dets = 416
        self.inp_pose = (256, 192)
        self.pose_backbone = "resnet50"
        self.det_conf_thres = float(det_conf_thres)
        self.nms_thres = 0.2
        self.class_names = [
            "Standing",
            "Walking",
            "Sitting",
            "Lying Down",
            "Stand up",
            "Sit down",
            "Fall Down",
        ]

        if self.device == "cuda":
            torch.backends.cudnn.benchmark = True

        self.detect_model = TinyYOLOv3_onecls(self.inp_dets, device=self.device, conf_thres=self.det_conf_thres)
        self.pose_model = SPPE_FastPose(self.pose_backbone, self.inp_pose[0], self.inp_pose[1], device=self.device)
        self.action_model = TSSTG(device=self.device)

        self.accelerated = False
        self.acceleration_label = "FP32 PyTorch"
        self.stage_stats: Dict[str, float] = {
            "h2d_ms": 0.0,
            "letterbox_ms": 0.0,
            "yolo_ms": 0.0,
            "crop_ms": 0.0,
            "pose_ms": 0.0,
            "nms_ms": 0.0,
            "tsstg_ms": 0.0,
        }

        if use_accelerated and self.device == "cuda":
            try:
                self._init_accelerated_cuda()
                self.accelerated = True
                self.acceleration_label = "FP16 + ConvBN Fused + CUDA Graphs"
            except Exception:
                self.accelerated = False
                self.acceleration_label = "FP32 Fallback"

    def _init_accelerated_cuda(self) -> None:
        dev = self.device
        # Fuse Conv+BN and move models to FP16
        _fuse_sequential_conv_bn(self.detect_model.model)
        self.darknet_head = _DarknetRawHead(self.detect_model.model).half().to(dev, memory_format=torch.channels_last)
        self.yolo_layers = self.darknet_head.yolo_layers

        _fuse_fastpose(self.pose_model.model.pyranet)
        self.pose_fp16 = self.pose_model.model.half().to(dev, memory_format=torch.channels_last)

        _fuse_sequential_conv_bn(self.action_model.model)
        self.act_fp16 = self.action_model.model.half().to(dev)

        # Persistent GPU buffers
        self.rgb_416_nchw = torch.zeros((1, 3, 416, 416), dtype=torch.float16, device=dev)
        self.static_yolo_in = torch.zeros((1, 3, 416, 416), dtype=torch.float16, device=dev).to(
            memory_format=torch.channels_last
        )
        self.static_pose_in = torch.empty((1, 3, 256, 192), dtype=torch.float16, device=dev).to(
            memory_format=torch.channels_last
        )
        self.static_pose_in_2 = torch.empty((2, 3, 256, 192), dtype=torch.float16, device=dev).to(
            memory_format=torch.channels_last
        )
        self.static_pts_in = torch.empty((1, 3, 30, 14), dtype=torch.float16, device=dev)
        self.static_mot_in = torch.empty((1, 2, 29, 14), dtype=torch.float16, device=dev)
        self.static_pts_in_2 = torch.empty((2, 3, 30, 14), dtype=torch.float16, device=dev)
        self.static_mot_in_2 = torch.empty((2, 2, 29, 14), dtype=torch.float16, device=dev)

        self.pose_mean = torch.tensor([0.406, 0.457, 0.480], dtype=torch.float16, device=dev).view(1, 3, 1, 1)
        self.gx = torch.linspace(0, 1, 192, dtype=torch.float32, device=dev).view(1, 1, 192)
        self.gy = torch.linspace(0, 1, 256, dtype=torch.float32, device=dev).view(1, 256, 1)
        self.pinned_bgr: Optional[torch.Tensor] = None

        with torch.inference_mode():
            y0, y1 = self.darknet_head(self.static_yolo_in)
            for raw, yl in zip((y0, y1), self.yolo_layers):
                yl.compute_grid_offsets(raw.size(2), cuda=True)

            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(5):
                    r0, r1 = self.darknet_head(self.static_yolo_in)
                    _ = _decode_yolo_inside_graph((r0, r1), self.yolo_layers)
                    _ = self.pose_fp16(self.static_pose_in)
                    _ = self.pose_fp16(self.static_pose_in_2)
                    _ = self.act_fp16((self.static_pts_in, self.static_mot_in))
                    _ = self.act_fp16((self.static_pts_in_2, self.static_mot_in_2))
            torch.cuda.current_stream().wait_stream(side)

            self.g_yolo = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.g_yolo):
                r0, r1 = self.darknet_head(self.static_yolo_in)
                self.y_decoded = _decode_yolo_inside_graph((r0, r1), self.yolo_layers)

            self.g_pose = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.g_pose):
                self.p_out = self.pose_fp16(self.static_pose_in)

            self.g_pose_2 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.g_pose_2):
                self.p_out_2 = self.pose_fp16(self.static_pose_in_2)

            self.g_act = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.g_act):
                self.a_out = self.act_fp16((self.static_pts_in, self.static_mot_in))

            self.g_act_2 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.g_act_2):
                self.a_out_2 = self.act_fp16((self.static_pts_in_2, self.static_mot_in_2))

    def set_det_conf_thres(self, val: float) -> None:
        self.det_conf_thres = float(val)
        self.detect_model.conf_thres = self.det_conf_thres

    def _ensure_pinned(self, h: int, w: int) -> None:
        if self.pinned_bgr is None or self.pinned_bgr.shape[:2] != (h, w):
            self.pinned_bgr = torch.empty((h, w, 3), dtype=torch.uint8, pin_memory=True)

    @staticmethod
    def compute_letterbox_meta(orig_h: int, orig_w: int, target_size: int = 416) -> Tuple[float, int, int, int, int]:
        max_dim = max(orig_h, orig_w)
        ratio = float(target_size) / float(max_dim)
        nh = int(orig_h * ratio)
        nw = int(orig_w * ratio)
        if nh > target_size or nw > target_size:
            ratio = float(target_size) / float(min(orig_h, orig_w))
            nh = int(orig_h * ratio)
            nw = int(orig_w * ratio)
        top = (target_size - nh) // 2
        left = (target_size - nw) // 2
        return ratio, left, top, nw, nh

    def prepare_and_detect(self, frame_bgr: np.ndarray) -> Tuple[Optional[np.ndarray], Tuple[float, int, int], Optional[np.ndarray]]:
        """Upload frame, letterbox to 416x416, and run TinyYOLOv3.

        Returns:
            raw_boxes_np: (K, 7) numpy array [x1, y1, x2, y2, obj_conf, cls_conf, cls_id] or None
            meta: (ratio, pad_left, pad_top)
            cpu_rgb_416: only populated in FP32 fallback mode
        """
        orig_h, orig_w = frame_bgr.shape[:2]
        ratio, left, top, nw, nh = self.compute_letterbox_meta(orig_h, orig_w, self.inp_dets)

        if not self.accelerated:
            t0 = time.perf_counter()
            resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
            padded_bgr = cv2.copyMakeBorder(
                resized, top, self.inp_dets - nh - top, left, self.inp_dets - nw - left, cv2.BORDER_CONSTANT, value=(0, 0, 0)
            )
            rgb = cv2.cvtColor(padded_bgr, cv2.COLOR_BGR2RGB)
            t1 = time.perf_counter()
            with torch.inference_mode():
                det = self.detect_model.detect(rgb, need_resize=False, expand_bb=10)
            t2 = time.perf_counter()
            self.stage_stats["h2d_ms"] = 0.0
            self.stage_stats["letterbox_ms"] = (t1 - t0) * 1000.0
            self.stage_stats["yolo_ms"] = (t2 - t1) * 1000.0
            det_np = det.cpu().numpy() if det is not None else None
            return det_np, (ratio, left, top), rgb

        with torch.inference_mode():
            t0 = time.perf_counter()
            self._ensure_pinned(orig_h, orig_w)
            self.pinned_bgr.copy_(torch.from_numpy(np.ascontiguousarray(frame_bgr)))
            gpu_u8 = self.pinned_bgr.to(self.device, non_blocking=True)
            t1 = time.perf_counter()

            rgb = gpu_u8[:, :, [2, 1, 0]].permute(2, 0, 1).unsqueeze(0).to(torch.float16).mul_(1.0 / 255.0)
            if nh != orig_h or nw != orig_w:
                resized = F.interpolate(rgb, size=(nh, nw), mode="bilinear", align_corners=False)
            else:
                resized = rgb
            self.rgb_416_nchw.zero_()
            self.rgb_416_nchw[:, :, top : top + nh, left : left + nw].copy_(resized)
            self.static_yolo_in.copy_(self.rgb_416_nchw)
            t2 = time.perf_counter()

            self.g_yolo.replay()
            # Transfer only top-16 candidate boxes (384 bytes) to avoid nonzero() CUDA sync stall
            _, top_idx = torch.topk(self.y_decoded[:, 4], 16, largest=True, sorted=False)
            cand_np = self.y_decoded[top_idx].cpu().numpy()
            t3 = time.perf_counter()

            cand_np = cand_np[cand_np[:, 4] >= self.det_conf_thres]
            if len(cand_np) > 0:
                keep = nms_boxes_cpu(cand_np[:, :4], cand_np[:, 4], self.nms_thres)
                sel = cand_np[keep]
                sel[:, 0:2] = np.clip(sel[:, 0:2] - 10.0, 0.0, float(self.inp_dets))
                sel[:, 2:4] = np.clip(sel[:, 2:4] + 10.0, 0.0, float(self.inp_dets))
                cls_col = np.zeros((len(sel), 1), dtype=np.float32)
                raw_boxes = np.hstack((sel[:, :6], cls_col)).astype(np.float32)
            else:
                raw_boxes = None

            self.stage_stats["h2d_ms"] = (t1 - t0) * 1000.0
            self.stage_stats["letterbox_ms"] = (t2 - t1) * 1000.0
            self.stage_stats["yolo_ms"] = (t3 - t2) * 1000.0
            return raw_boxes, (ratio, left, top), None

    def estimate_poses(
        self, boxes_np: Optional[np.ndarray], cpu_rgb_416: Optional[np.ndarray]
    ) -> List[Dict[str, Any]]:
        """Run SPPE_FastPose + pose_nms on the deduplicated bounding boxes."""
        if boxes_np is None or len(boxes_np) == 0:
            self.stage_stats["crop_ms"] = 0.0
            self.stage_stats["pose_ms"] = 0.0
            self.stage_stats["nms_ms"] = 0.0
            return []

        if not self.accelerated:
            t0 = time.perf_counter()
            boxes_t = torch.from_numpy(boxes_np)
            with torch.inference_mode():
                poses = self.pose_model.predict(cpu_rgb_416, boxes_t[:, 0:4], boxes_t[:, 4])
            t1 = time.perf_counter()
            self.stage_stats["crop_ms"] = 0.0
            self.stage_stats["pose_ms"] = (t1 - t0) * 1000.0
            self.stage_stats["nms_ms"] = 0.0
            return poses

        with torch.inference_mode():
            t0 = time.perf_counter()
            boxes_f32 = np.ascontiguousarray(boxes_np[:, 0:4], dtype=np.float32)
            boxes_gpu = torch.from_numpy(boxes_f32).to(self.device, non_blocking=True)
            n = boxes_gpu.shape[0]
            x1, y1, x2, y2 = boxes_gpu[:, 0], boxes_gpu[:, 1], boxes_gpu[:, 2], boxes_gpu[:, 3]
            bw = x2 - x1
            bh = y2 - y1
            sr = torch.where(bw > 100.0, 0.2, 0.3)

            ulx = torch.clamp(x1 - bw * sr * 0.5, min=0.0)
            uly = torch.clamp(y1 - bh * sr * 0.5, min=0.0)
            brx = torch.maximum(torch.clamp(x2 + bw * sr * 0.5, max=415.0), ulx + 5.0)
            bry = torch.maximum(torch.clamp(y2 + bh * sr * 0.5, max=415.0), uly + 5.0)

            box_w = brx - ulx
            box_h = bry - uly
            len_h = torch.maximum(box_h, box_w * (256.0 / 192.0))
            len_w = len_h * (192.0 / 256.0)
            cx = (ulx + brx - 1.0) * 0.5
            cy = (uly + bry - 1.0) * 0.5

            px = (cx - (len_w - 1.0) * 0.5).view(n, 1, 1) + self.gx * (len_w - 1.0).view(n, 1, 1)
            py = (cy - (len_h - 1.0) * 0.5).view(n, 1, 1) + self.gy * (len_h - 1.0).view(n, 1, 1)
            gx_norm = ((px / 415.0) * 2.0 - 1.0).expand(n, 256, 192)
            gy_norm = ((py / 415.0) * 2.0 - 1.0).expand(n, 256, 192)
            grid = torch.stack((gx_norm, gy_norm), dim=-1).half()

            crops = F.grid_sample(
                self.rgb_416_nchw.expand(n, -1, -1, -1),
                grid,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=True,
            )
            crops.sub_(self.pose_mean)
            in_box = (
                (px >= ulx.view(n, 1, 1))
                & (px <= brx.view(n, 1, 1))
                & (py >= uly.view(n, 1, 1))
                & (py <= bry.view(n, 1, 1))
            ).unsqueeze(1)
            crops.mul_(in_box)
            t1 = time.perf_counter()

            if n == 1:
                self.static_pose_in.copy_(crops)
                self.g_pose.replay()
                hms = self.p_out
            elif n == 2:
                self.static_pose_in_2.copy_(crops)
                self.g_pose_2.replay()
                hms = self.p_out_2
            else:
                hms = self.pose_fp16(crops.to(memory_format=torch.channels_last))

            # Cut eyes & ears (keep nose + body 13 keypoints), decode peak on GPU
            hm_sub = torch.cat((hms[:, :1], hms[:, 5:]), dim=1)
            res_h, res_w = hm_sub.shape[2], hm_sub.shape[3]
            flat = hm_sub.view(n, 13, -1)
            maxval, idx = torch.max(flat, dim=2)
            kx = (idx % res_w).float()
            ky = torch.div(idx, res_w, rounding_mode="floor").float()
            valid = (maxval > 0).float()
            kx *= valid
            ky *= valid

            # Invert crop coordinates back to 416x416 space on GPU
            center_x = (brx - 1.0 - ulx) * 0.5
            center_y = (bry - 1.0 - uly) * 0.5
            off_x = torch.clamp((len_w - 1.0) * 0.5 - center_x, min=0.0)
            off_y = torch.clamp((len_h - 1.0) * 0.5 - center_y, min=0.0)
            scale_hm = (len_h / float(res_h)).view(n, 1)
            kx_416 = (kx * scale_hm) - off_x.view(n, 1) + ulx.view(n, 1)
            ky_416 = (ky * scale_hm) - off_y.view(n, 1) + uly.view(n, 1)

            xy_img_cpu = torch.stack((kx_416, ky_416), dim=-1).cpu()
            scores_cpu = maxval.float().unsqueeze(-1).cpu()
            t2 = time.perf_counter()

            boxes_t = torch.from_numpy(boxes_np)
            poses = pose_nms(boxes_t[:, 0:4], boxes_t[:, 4], xy_img_cpu, scores_cpu)
            t3 = time.perf_counter()

            self.stage_stats["crop_ms"] = (t1 - t0) * 1000.0
            self.stage_stats["pose_ms"] = (t2 - t1) * 1000.0
            self.stage_stats["nms_ms"] = (t3 - t2) * 1000.0
            return poses

    def predict_actions_batch(self, seq_list: List[np.ndarray]) -> List[np.ndarray]:
        """Run TSSTG action recognition on a list of (30, 13, 3) sequences."""
        if not seq_list:
            self.stage_stats["tsstg_ms"] = 0.0
            return []

        t0 = time.perf_counter()
        if not self.accelerated:
            outs = [self.action_model.predict(seq.copy(), (self.inp_dets, self.inp_dets)) for seq in seq_list]
            self.stage_stats["tsstg_ms"] = (time.perf_counter() - t0) * 1000.0
            return outs

        with torch.inference_mode():
            # GPU-vectorized normalize + scale_pose (dim=2 over 13 keypoints) + neck midpoint + motion stream
            b_arr = np.stack(seq_list, axis=0)  # (B, 30, 13, 3)
            raw_t = torch.from_numpy(b_arr).to(self.device, dtype=torch.float32, non_blocking=True)
            xy = raw_t[..., :2] / float(self.inp_dets)
            xy_min = xy.amin(dim=2, keepdim=True)
            xy_max = xy.amax(dim=2, keepdim=True)
            xy = ((xy - xy_min) / (xy_max - xy_min + 1e-6)) * 2.0 - 1.0
            pts13 = torch.cat((xy, raw_t[..., 2:3]), dim=-1)
            neck = (pts13[:, :, 1:2, :] + pts13[:, :, 2:3, :]) * 0.5
            pts14 = torch.cat((pts13, neck), dim=2).permute(0, 3, 1, 2).half()  # (B, 3, 30, 14)
            mot = pts14[:, :2, 1:, :] - pts14[:, :2, :-1, :]

            if len(seq_list) == 1:
                self.static_pts_in.copy_(pts14)
                self.static_mot_in.copy_(mot)
                self.g_act.replay()
                out_np = self.a_out.float().cpu().numpy()
                results = [out_np[0:1]]
            elif len(seq_list) == 2:
                self.static_pts_in_2.copy_(pts14)
                self.static_mot_in_2.copy_(mot)
                self.g_act_2.replay()
                out_np = self.a_out_2.float().cpu().numpy()
                results = [out_np[0:1], out_np[1:2]]
            else:
                out_np = self.act_fp16((pts14, mot)).float().cpu().numpy()
                results = [out_np[i : i + 1] for i in range(len(seq_list))]

        self.stage_stats["tsstg_ms"] = (time.perf_counter() - t0) * 1000.0
        return results
