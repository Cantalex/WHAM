import os.path as osp
from collections import defaultdict

import cv2
import torch
import joblib
import numpy as np
from loguru import logger
from progress.bar import Bar
from scipy.spatial.transform import Rotation as R

from app.inference.wham.thirdparty.wham.lib.models.smplify.smplify_h import TemporalSMPLify_h
from app.inference.wham.thirdparty.wham.lib.utils.inference_utils import adjust_slam_to_origin
from app.inference.wham.thirdparty.wham.lib.data.datasets import CustomDataset
from app.inference.wham.thirdparty.wham.lib.utils.imutils import avg_preds
from app.inference.wham.thirdparty.wham.lib.utils.transforms import matrix_to_axis_angle
from app.inference.wham.thirdparty.wham.lib.models.preproc.detector import DetectionModel
from app.inference.wham.thirdparty.wham.lib.models.preproc.extractor import FeatureExtractor
from app.inference.wham.thirdparty.wham.lib.models.smplify import TemporalSMPLify


class WHAMRun:
    def __init__(self, cfg, slam_type, run_global, device='cuda'):
        self.cfg = cfg
        self.device = device
        self._run_global = True
        if slam_type=='standard' and run_global:
            try: 
                from app.inference.wham.thirdparty.wham.lib.models.preproc.slam import SLAMModel
                self._run_global = True
            except: 
                logger.info('DPVO is not properly installed. Only estimate in local coordinates !')
                self._run_global = False

    def initialize_video(self, video_path):
        cap = cv2.VideoCapture(video_path)
        assert cap.isOpened(), f'Faild to load video file {video_path}'

        fps = cap.get(cv2.CAP_PROP_FPS)
        length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width, height = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)

        return cap, fps, length, width, height
    
    def get_adjusted_slam(self, slam_results, slam_type, run_global):
        if not run_global:
            adjusted_slam = slam_results
            initial_rotation = None
            initial_translation = None
        elif slam_type == "standard":
            adjusted_slam = slam_results
            initial_rotation = R.identity()
            initial_translation = np.array([0, 0, 0])
        else:
            adjusted_slam, initial_rotation, initial_translation = adjust_slam_to_origin(slam_results)
        return adjusted_slam, initial_rotation, initial_translation

    @torch.no_grad()
    def preprocess(self, video, slam_dir, intrinsics_dir, output_pth, slam_type, run_global):
        standard = False
        if slam_type=="standard":
            standard = True

        cap, fps, length, width, height = self.initialize_video(video)
        if intrinsics_dir is not None:
            K_np = np.load(intrinsics_dir)
            K_torch = torch.tensor(K_np, dtype=torch.float32).unsqueeze(0)
        else:
            K_np = None
            K_torch = None

        if standard and intrinsics_dir is not None:
            calib = f'{output_pth}/calib.txt'
            fx, fy = K_np[0, 0], K_np[1, 1]
            cx, cy = K_np[0, 2], K_np[1, 2]

            with open(calib, 'w') as fopen:
                fopen.write(f'{fx} {fy} {cx} {cy}')
        else:
            calib = None

        ############### TO DO ########################
        # if not (osp.exists(osp.join(output_pth, 'tracking_results.pth')) and 
        #         osp.exists(osp.join(output_pth, f'slam_results_{slam_type}.pth'))):
        if not (osp.exists(osp.join(output_pth, 'tracking_results.pth')) and 
                osp.exists(osp.join(output_pth, 'slam_results.pth'))):
            detector = DetectionModel(self.cfg.DEVICE.lower())
            extractor = FeatureExtractor(self.cfg.DEVICE.lower(), self.cfg.FLIP_EVAL)

            slam = None
            if standard and run_global:
                from app.inference.wham.thirdparty.wham.lib.models.preproc.slam import SLAMModel
                slam = SLAMModel(video, output_pth, width, height, calib)            

            bar = Bar('Preprocess: 2D detection', fill='#', max=length)

            while cap.isOpened():
                flag, img = cap.read()
                if not flag: break

                # 2D detection and tracking
                detector.track(img, fps, length)

                if standard and slam is not None:
                    slam.track()

                bar.next()

            tracking_results = detector.process(fps)

            if not run_global:
                slam_results = np.zeros((length, 7))
                slam_results[:, 3] = 1.0
            else:
                if standard and slam is not None:
                    slam_results = slam.process()
                elif slam_dir is not None:
                    slam_results = np.load(slam_dir)
                else:
                    raise ValueError('slam_dir cannot be None when run_global on aria or custom.')

            adjusted_slam, initial_rotation, initial_translation = self.get_adjusted_slam(slam_results, slam_type, run_global)


            cap.release()

            tracking_results = extractor.run(video, tracking_results)

            # Save the processed data
            joblib.dump(tracking_results, osp.join(output_pth, 'tracking_results.pth'))
            joblib.dump(slam_results, osp.join(output_pth, f'slam_results_{slam_type}.pth'))
            logger.info('Complete Data preprocessing!')
        else:
            ############### TO DO ########################
            # tracking_results = joblib.load(osp.join(output_pth, 'tracking_results.pth'))
            # slam_results = joblib.load(osp.join(output_pth, f'slam_results_{slam_type}.pth'))
            tracking_results = joblib.load(osp.join(output_pth, 'tracking_results.pth'))
            slam_results = np.load(slam_dir)

            adjusted_slam, initial_rotation, initial_translation = self.get_adjusted_slam(slam_results, slam_type, run_global)
            logger.info(f'Already processed data exists at {output_pth} ! Load the data .')

        return tracking_results, adjusted_slam, initial_rotation, initial_translation, K_torch, K_np, width, height, fps
    
    @torch.no_grad()
    def wham(self, results, network, dataset, smpl, subj, run_smplify, width, height, real_subject_height):
        if self.cfg.FLIP_EVAL:
            # Forward pass with flipped input
            flipped_batch = dataset.load_data(subj, True)
            _id, x, inits, features, mask, init_root, cam_angvel, frame_id, kwargs = flipped_batch
            flipped_pred = network(x, inits, features, mask=mask, init_root=init_root, cam_angvel=cam_angvel, return_y_up=True, **kwargs)
            
            # Forward pass with normal input
            batch = dataset.load_data(subj)
            _id, x, inits, features, mask, init_root, cam_angvel, frame_id, kwargs = batch
            pred = network(x, inits, features, mask=mask, init_root=init_root, cam_angvel=cam_angvel, return_y_up=True, **kwargs)
            
            # Merge two predictions
            flipped_pose, flipped_shape = flipped_pred['pose'].squeeze(0), flipped_pred['betas'].squeeze(0)
            pose, shape = pred['pose'].squeeze(0), pred['betas'].squeeze(0)
            flipped_pose, pose = flipped_pose.reshape(-1, 24, 6), pose.reshape(-1, 24, 6)
            avg_pose, avg_shape = avg_preds(pose, shape, flipped_pose, flipped_shape)
            avg_pose = avg_pose.reshape(-1, 144)
            avg_contact = (flipped_pred['contact'][..., [2, 3, 0, 1]] + pred['contact']) / 2
            
            # Refine trajectory with merged prediction
            network.pred_pose = avg_pose.view_as(network.pred_pose)
            network.pred_shape = avg_shape.view_as(network.pred_shape)
            network.pred_contact = avg_contact.view_as(network.pred_contact)
            output = network.forward_smpl(**kwargs)
            pred = network.refine_trajectory(output, cam_angvel, return_y_up=True)
        
        else:
            # data
            batch = dataset.load_data(subj)
            _id, x, inits, features, mask, init_root, cam_angvel, frame_id, kwargs = batch
            
            # inference
            pred = network(x, inits, features, mask=mask, init_root=init_root, cam_angvel=cam_angvel, return_y_up=True, **kwargs)

        
        # if False:
        if run_smplify:
            if real_subject_height is not None:
                smplify = TemporalSMPLify_h(smpl, img_w=width, img_h=height, device=self.cfg.DEVICE, real_subject_height=real_subject_height)
            else:
                smplify = TemporalSMPLify(smpl, img_w=width, img_h=height, device=self.cfg.DEVICE)

            input_keypoints = dataset.tracking_results[_id]['keypoints']
            pred = smplify.fit(pred, input_keypoints, **kwargs)
            
            with torch.no_grad():
                network.pred_pose = pred['pose']
                network.pred_shape = pred['betas']
                network.pred_cam = pred['cam']
                output = network.forward_smpl(**kwargs)
                pred = network.refine_trajectory(output, cam_angvel, return_y_up=True)
        
        # ========= Store results ========= #
        pred_body_pose = matrix_to_axis_angle(pred['poses_body']).cpu().numpy().reshape(-1, 69)
        pred_root = matrix_to_axis_angle(pred['poses_root_cam']).cpu().numpy().reshape(-1, 3)
        pred_root_world = matrix_to_axis_angle(pred['poses_root_world']).cpu().numpy().reshape(-1, 3)
        pred_pose = np.concatenate((pred_root, pred_body_pose), axis=-1)
        pred_pose_world = np.concatenate((pred_root_world, pred_body_pose), axis=-1)
        pred_trans = (pred['trans_cam'] - network.output.offset).cpu().numpy()
        
        results[_id]['pose'] = pred_pose
        results[_id]['trans'] = pred_trans
        results[_id]['pose_world'] = pred_pose_world
        results[_id]['trans_world'] = pred['trans_world'].cpu().squeeze(0).numpy()
        results[_id]['betas'] = pred['betas'].cpu().squeeze(0).numpy()
        results[_id]['verts'] = (pred['verts_cam'] + pred['trans_cam'].unsqueeze(1)).cpu().numpy()
        results[_id]['frame_ids'] = frame_id
            
    def visualize(self, video, results, K_np, network, output_pth, run_global):
        """
        Visualization method.
        """
        from app.inference.wham.thirdparty.wham.lib.vis.run_vis import run_vis_on_demo
        with torch.no_grad():
            run_vis_on_demo(self.cfg, video, results, K_np, output_pth, network.smpl, vis_global=run_global)

    def run(self, video, output_pth, network, smpl, intrinsics_dir=None, slam_dir=None, visualize=False, run_smplify=True, slam_type=None, run_global=False, real_subject_height=None):
        # Whether or not estimating motion in global coordinates
        run_global = run_global and self._run_global

        tracking_results, adjusted_slam, initial_rotation, initial_translation, K_torch, K_np, width, height, fps = self.preprocess(
            video, slam_dir, intrinsics_dir, output_pth, slam_type, run_global)

        # Build dataset
        dataset = CustomDataset(self.cfg, tracking_results, adjusted_slam, width, height, fps, K_torch)

        # run WHAM
        results = defaultdict(dict)

        n_subjs = len(dataset)
        for subj in range(n_subjs):
            self.wham(results, network, dataset, smpl, subj, run_smplify, width, height, real_subject_height)

        # Build output filename and save
        slam_tag = f"_{slam_type}" if slam_type else ""
        height_tag = "_with_height" if real_subject_height is not None else ""
        output_file = osp.join(output_pth, f"wham_output{slam_tag}{height_tag}.pkl")

        joblib.dump(results, output_file)

        # if visualize:
        #     self.visualize(video, results, K_np, network, output_pth, run_global=run_global)

        return initial_rotation, initial_translation, results, run_global