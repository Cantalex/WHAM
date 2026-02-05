import os
import torch
from tqdm import tqdm

from thirdparty.wham.lib.models import build_body_model
from .losses import SMPLifyLoss

class TemporalSMPLify_h():
    
    def __init__(self, 
                 smpl=None,
                 lr=1e-2,
                 num_iters=5,
                 num_steps=10,
                 img_w=None,
                 img_h=None,
                 device=None,
                 real_subject_height=None
                 ):
        
        self.smpl = smpl
        self.lr = lr
        self.num_iters = num_iters
        self.num_steps = num_steps
        self.img_w = img_w
        self.img_h = img_h
        self.device = device
        self.real_subject_height=real_subject_height
        
    def fit(self, init_pred, keypoints, bbox, **kwargs):
        def to_params(param):
            return torch.from_numpy(param).float().to(self.device).requires_grad_(True)

        pose = init_pred['pose'].detach().cpu().numpy()
        betas = init_pred['betas'].detach().cpu().numpy()
        cam = init_pred['cam'].detach().cpu().numpy()
        keypoints = torch.from_numpy(keypoints).float().unsqueeze(0).to(self.device)

        BN = pose.shape[1]
        lr = self.lr

        # Prepare parameters
        pose_param = to_params(pose)
        betas_param = to_params(betas)
        cam_param = to_params(cam)

        ########################################
        # Stage 0: Shape + cam (high height weight, low keypoint weight)
        loss_fn = SMPLifyLoss(
            init_pose=pose,
            device=self.device,
            real_height_cm=self.real_subject_height,
            height_loss_weight=10000,  # strong height constraint
            **kwargs
        )

        optimizer = torch.optim.LBFGS(
            [betas_param, cam_param], 
            lr=lr, 
            max_iter=self.num_iters, 
            line_search_fn='strong_wolfe'
        )
        closure = loss_fn.create_closure(
            optimizer, self.smpl, [pose_param, betas_param, cam_param], bbox, keypoints
        )

        for j in (j_bar := tqdm(range(self.num_steps), leave=False, desc='Stage 0 - Init')):
            optimizer.zero_grad()
            loss = optimizer.step(closure)
            j_bar.set_postfix_str(f'Loss: {loss.item():.1f}')

        ########################################
        # Stage 1: Full optimization (lower height weight, higher keypoint weight)
        loss_fn = SMPLifyLoss(
            init_pose=pose,
            device=self.device,
            real_height_cm=self.real_subject_height,
            height_loss_weight=200,  # reduced height constraint
            **kwargs
        )

        optimizer = torch.optim.LBFGS(
            [pose_param, betas_param, cam_param], 
            lr=lr * BN, 
            max_iter=self.num_iters, 
            line_search_fn='strong_wolfe'
        )
        closure = loss_fn.create_closure(
            optimizer, self.smpl, [pose_param, betas_param, cam_param], bbox, keypoints
        )

        for j in (j_bar := tqdm(range(self.num_steps), leave=False, desc='Stage 1 - Full Refinement')):
            optimizer.zero_grad()
            loss = optimizer.step(closure)
            j_bar.set_postfix_str(f'Loss: {loss.item():.1f}')

        ########################################
        # Save final outputs
        init_pred['pose'] = pose_param.detach()
        init_pred['betas'] = betas_param.detach()
        init_pred['cam'] = cam_param.detach()

        return init_pred
