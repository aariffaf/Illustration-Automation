import torch


def box_area(b):
    return (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])


def nms(boxes, scores, iou_threshold):
    thr = iou_threshold
    order = scores.argsort(descending=True)
    keep = []
    area = box_area(boxes)
    while order.numel() > 0:
        i = int(order[0]); keep.append(i)
        if order.numel() == 1:
            break
        rest = order[1:]
        lt = torch.maximum(boxes[i, :2], boxes[rest, :2]); rb = torch.minimum(boxes[i, 2:], boxes[rest, 2:])
        inter = (rb - lt).clamp(min=0).prod(1)
        iou = inter / (area[i] + area[rest] - inter)
        order = rest[iou <= thr]
    return torch.tensor(keep, dtype=torch.long)


def batched_nms(boxes, scores, idxs, iou_threshold):
    thr = iou_threshold
    """same result as torchvision: boxes of different categories never suppress each other."""
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long)
    off = idxs.to(boxes) * (boxes.max() + 1)
    keep = nms(boxes + off[:, None], scores, thr)
    return keep[scores[keep].argsort(descending=True)]
