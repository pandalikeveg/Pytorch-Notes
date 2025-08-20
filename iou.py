import torch


"""xywh转xyxy"""
def xywh2xyxy(xywh):
    if len(xywh.shape) < 1 or xywh[0].shape < 4:
        return
    c_xy = xywh[:2]

    w = xywh[2]

    h = xywh[3]

    lt = torch.zeros(2)
    lt[0] = c_xy[0] - w / 2
    lt[1]  =c_xy[1] - h / 2

    rb = torch.zeros(2)
    rb[0] = c_xy[0] + w / 2
    rb[1] = c_xy[1] + h / 2

    return lt.cat(rb)



"""
计算两个矩形框的IOU
"""
def iou(xyxys):
    if len(xyxys.shape) < 2 or len(xyxys[1]) < 4:
        return
    tl0 = xyxys[0][:2] 
    br0 = xyxys[0][2:4]

    tl1 = xyxys[1][:2]
    br1 = xyxys[1][2:4]

    tl, _ = torch.max(torch.stack([tl0, tl1]), dim=0)
    br, _ = torch.min(torch.stack([br0, br1]), dim=0)

    area0 = (br0[0] - tl0[0]) * (br0[1] - tl0[1])
    area1 = (br1[0] - tl1[0]) * (br1[1] - tl1[1])
    area_intersection = (br[0] - tl[0]) * (br[1] - tl[1])  
    if area_intersection < 0:
        area_intersection = 0 
    return area_intersection.to(torch.float32) / (area0.to(torch.float32) + area1.to(torch.float32) - area_intersection.to(torch.float32))



if __name__ == "__main__":
    t1 = torch.tensor([1, 1, 4, 4], dtype = torch.float32)
    t2 = torch.tensor([2, 2, 8, 8], dtype = torch.float32)

    st = torch.stack([t1, t2])
    c_st = torch.cat([t1, t2])
    print(st)
    print(c_st)
    #print(iou(st))