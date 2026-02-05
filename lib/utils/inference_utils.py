
import numpy as np
from scipy.spatial.transform import Rotation as R

def adjust_slam_to_origin(rotated_slam_results):
    """
    Adjust rotated_slam_results so that the first frame is at (0,0,0) with identity quaternion (1,0,0,0).
    """
    # Extract the first frame's transformation
    x0, y0, z0, qw0, qx0, qy0, qz0 = rotated_slam_results[0]

    # Convert the first frame's quaternion to a rotation matrix (ensure correct order)
    initial_rotation = R.from_quat([qx0, qy0, qz0, qw0])  # (x, y, z, w)
    inv_rotation = initial_rotation.inv()  # Get the inverse rotation

    # Prepare the adjusted SLAM results
    adjusted_slam_results = np.zeros_like(rotated_slam_results)

    for i in range(len(rotated_slam_results)):
        x, y, z, qw, qx, qy, qz = rotated_slam_results[i]
        
        # Convert current quaternion correctly
        current_rotation = R.from_quat([qx, qy, qz, qw])  # (x, y, z, w)
        
        # Correct quaternion multiplication order
        new_rotation = inv_rotation * current_rotation  # Apply inverse rotation correctly
        new_quat = new_rotation.as_quat()  # Returns (x, y, z, w)

        # Adjust translation (apply inverse rotation and shift)
        translation = np.array([x - x0, y - y0, z - z0])
        new_translation = inv_rotation.apply(translation)

        # Store adjusted values (ensure correct quaternion format)
        adjusted_slam_results[i] = np.hstack((new_translation, new_quat))  # Convert to (x, y, z, w)

    return adjusted_slam_results, initial_rotation, np.array([x0, y0, z0])