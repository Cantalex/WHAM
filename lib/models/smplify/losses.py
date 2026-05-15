import torch
from pathlib import Path
from smplx import SMPL

def gmof(x, sigma):
    """
    Geman-McClure error function
    """
    x_squared = x ** 2
    sigma_squared = sigma ** 2
    return (sigma_squared * x_squared) / (sigma_squared + x_squared)


def compute_jitter(x):
    """
    Compute jitter for the input tensor
    """
    return torch.linalg.norm(x[:, 2:] + x[:, :-2] - 2 * x[:, 1:-1], dim=-1)


class SMPLifyLoss(torch.nn.Module):
    def __init__(self, 
                 res,
                 cam_intrinsics,
                 init_pose, 
                 device,
                 real_height_cm=None,
                 height_loss_weight=500,
                 **kwargs
                 ):
        
        super().__init__()
        
        self.res = res
        self.cam_intrinsics = cam_intrinsics
        self.init_pose = torch.from_numpy(init_pose).float().to(device)

        self.real_height_m = None
        if real_height_cm is not None:
            self.real_height_m = real_height_cm / 100.0  # SMPL is in meters
        self.height_loss_weight = height_loss_weight

        # Initialize measurer once
        smpl_model_path = Path('app/inference/wham/thirdparty/wham/dataset/body_models/smpl/')
        self.smpl= SMPL(model_path=smpl_model_path, gender='neutral').to(device)
        
        
    def forward(self, output, params, input_keypoints, bbox, 
                reprojection_weight=100., regularize_weight=60.0, 
                consistency_weight=10.0, sprior_weight=0.04, 
                smooth_weight=20.0, sigma=100):
        
        pose, shape, cam = params
        scale = bbox[..., 2:].unsqueeze(-1) * 200.
        
        # Loss 1. Data term
        pred_keypoints = output.full_joints2d[..., :17, :]
        joints_conf = input_keypoints[..., -1:]
        reprojection_error = gmof(pred_keypoints - input_keypoints[..., :-1], sigma)
        reprojection_error = ((reprojection_error * joints_conf) / scale).mean()
        
        # Loss 2. Regularization term
        regularize_error = torch.linalg.norm(pose - self.init_pose, dim=-1).mean()
        
        # Loss 3. Shape prior and consistency error
        consistency_error = shape.std(dim=1).mean()
        sprior_error = torch.linalg.norm(shape, dim=-1).mean()
        shape_error = sprior_weight * sprior_error + consistency_weight * consistency_error
        
        # Loss 4. Smooth loss
        pose_diff = compute_jitter(pose).mean()
        cam_diff = compute_jitter(cam).mean()
        smooth_error = pose_diff + cam_diff

        # Loss 5. Height loss (fixed with real SMPL model)
        height_error = torch.tensor(0.0, device=pose.device)
        if self.real_height_m is not None:
            # Create a T-pose: all joints at zero
            tpose_pose = torch.zeros((shape.shape[0], 72), device=shape.device)  # (batch_size, 72)

            # Pick first frame betas (shape should not vary across frames)
            betas = shape[:, 0, :].squeeze(0)  # (10,)

            # Add batch dimension if needed
            betas = betas.unsqueeze(0)  # (1, 10)

            # Now betas are OK to use
            smpl_output = self.smpl(
                betas=betas,
                body_pose=tpose_pose[:, 3:],
                global_orient=tpose_pose[:, :3],
                transl=None
            )

            vertices = smpl_output.vertices  # (batch_size, 6890, 3)

            # Measure height
            max_y = vertices[:, :, 1].max(dim=1).values  # Y-axis assumed UP
            min_y = vertices[:, :, 1].min(dim=1).values
            measured_height_m = max_y - min_y

            # Height loss
            height_error = (measured_height_m - self.real_height_m).pow(2).mean()
            # print("Measured height (m):", measured_height_m)

        
        # Sum up losses
        loss = {
            'reprojection': reprojection_weight * reprojection_error,
            'regularize': regularize_weight * regularize_error,
            'shape': shape_error,
            'smooth': smooth_weight * smooth_error,
            'height': self.height_loss_weight * height_error
        }
        
        return loss
        
    def create_closure(self,
                       optimizer,
                       smpl, 
                       params,
                       bbox,
                       input_keypoints):
        
        def closure():
            optimizer.zero_grad()
            output = smpl(*params, cam_intrinsics=self.cam_intrinsics, bbox=bbox, res=self.res)
            
            loss_dict = self.forward(output, params, input_keypoints, bbox)
            loss = sum(loss_dict.values())
            loss.backward()
            return loss
        
        return closure