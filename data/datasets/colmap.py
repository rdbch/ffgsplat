import os
import cv2
import json
import torch

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import imageio.v2 as imageio
import numpy as np
from PIL import Image
from collections import OrderedDict
from types import SimpleNamespace

from pycolmap import SceneManager
from pycolmap.camera import Camera
from pycolmap.image import Image
from pycolmap.rotation import Quaternion
from tqdm import tqdm
from typing_extensions import assert_never

from ..normalize import (
    align_principal_axes,
    similarity_from_cameras,
    transform_cameras,
    transform_points,
)


def _get_rel_paths(path_dir: str) -> List[str]:
    """Recursively get relative paths of files in a directory."""
    paths = []
    for dp, dn, fn in os.walk(path_dir):
        for f in fn:
            paths.append(os.path.relpath(os.path.join(dp, f), path_dir))
    return paths


def _resize_image_folder(image_dir: str, resized_dir: str, factor: int) -> str:
    """Resize image folder."""
    print(f"Downscaling images by {factor}x from {image_dir} to {resized_dir}.")
    os.makedirs(resized_dir, exist_ok=True)

    image_files = _get_rel_paths(image_dir)
    for image_file in tqdm(image_files):
        image_path = os.path.join(image_dir, image_file)
        resized_path = os.path.join(
            resized_dir, os.path.splitext(image_file)[0] + ".png"
        )
        if os.path.isfile(resized_path):
            continue
        image = imageio.imread(image_path)[..., :3]
        resized_size = (
            int(round(image.shape[1] / factor)),
            int(round(image.shape[0] / factor)),
        )
        resized_image = np.array(
            Image.fromarray(image).resize(resized_size, Image.BICUBIC)
        )
        imageio.imwrite(resized_path, resized_image)
    return resized_dir


def centered_undistort_K(K: np.ndarray, params: np.ndarray, width: int, height: int) -> np.ndarray:
    """New pinhole K for undistorting to the full (width, height) frame with the principal point at the
    image centre (cx = W / 2, cy = H / 2: the DL3DV benchmark / COLMAP convention, which 3DGS / EDGS
    assume) and the smallest focal (one scale for x and y) whose undistortion map samples only inside
    the distorted image (no black pixels). Starts from getOptimalNewCameraMatrix(alpha 0,
    centerPrincipalPoint) and grows the focal by 0.05 % steps if the half-pixel shift of the centre
    needs it. Also used by jobs/dl3dv_convert/convert_scene.py (keep the two identical)."""
    newK, _ = cv2.getOptimalNewCameraMatrix(K, params, (width, height), 0, (width, height),
                                            centerPrincipalPoint=True)
    newK = np.array(newK, dtype=np.float64)
    newK[0, 2], newK[1, 2] = width / 2.0, height / 2.0
    for _ in range(200):
        m1, m2 = cv2.initUndistortRectifyMap(K, params, None, newK, (width, height), cv2.CV_32FC1)
        if (m1 >= 0).all() and (m1 <= width - 1).all() and (m2 >= 0).all() and (m2 <= height - 1).all():
            return newK
        newK[0, 0] *= 1.0005
        newK[1, 1] *= 1.0005
    raise RuntimeError("centered_undistort_K: no focal without black pixels")


@dataclass
class ParserConfig:
    """Config for `Parser`, structured so it can be embedded in an OmegaConf tree."""

    data_dir: str
    factor: int = 1
    normalize: bool = False
    test_every: int = 8
    # Read the COLMAP model from `sparse/0/colmap.json` (scripts/018_colmap_to_json.py:
    # cameras, poses, 3D points without tracks / 2D keypoints) instead of the binary
    # files through pycolmap; same values, ~100x faster. `point_indices` stays empty.
    colmap_json: bool = False
    # Distorted cameras (OPENCV, e.g. DL3DV-1K/10K): True = gsplat's behaviour, the
    # getOptimalNewCameraMatrix(alpha 0) K and a crop to its ROI. False = the full frame
    # with a centred principal point (`centered_undistort_K`; the benchmark convention,
    # assumed by EDGS / 3DGS: an off-centre K gave ~2 px EDGS reprojection errors on
    # DL3DV-1K), same K / size as the JPEG packages (jobs/dl3dv_convert). PINHOLE data
    # (Mip-NeRF 360, DL3DV benchmark) is never undistorted, so this does not apply.
    # Fisheye always crops (its mask is defined on the ROI).
    undistort_crop: bool = False
    gaussian_ckpt_path: Optional[str] = None
    """Path to a simple_trainer.py checkpoint (.pth) to load reference Gaussian
    parameters (means, scales, quats, opacities, sh0, shN) from."""


class Parser:
    """COLMAP parser.

    Each `_init_*` method fills in one group of attributes and is called, in
    order, from `__init__`; later methods depend on attributes set by earlier
    ones (see the call order below).
    """

    def __init__(self, cfg: ParserConfig):
        self.cfg = cfg

        # Extended metadata used by the Bilarf dataset; not derived from COLMAP.
        self.extconf = {
            "spiral_radius_scale": 1.0,
            "no_factor_suffix": False,
        }
        # Bounds if possible (only used in forward facing scenes).
        self.bounds = np.array([0.01, 1.0])

        # Set by _init_cameras_and_extrinsics:
        self.image_names: List[str] = []                      # (num_images,)
        self.camtoworlds: np.ndarray = None                   # (num_images, 4, 4)
        self.camera_ids: List[int] = []                       # (num_images,)
        self.Ks_dict: Dict[int, np.ndarray] = {}              # camera_id -> K
        self.params_dict: Dict[int, np.ndarray] = {}          # camera_id -> distortion params
        self.imsize_dict: Dict[int, Tuple[int, int]] = {}     # camera_id -> (width, height)
        self.mask_dict: Dict[int, Optional[np.ndarray]] = {}  # camera_id -> mask
        self.camtype: str = "perspective"                     # "perspective" | "fisheye"

        # Set by _init_image_paths:
        self.image_paths: List[str] = []             # (num_images,)

        # Set by _init_points3d:
        self.points: np.ndarray = None                  # (num_points, 3)
        self.points_err: np.ndarray = None              # (num_points,)
        self.points_rgb: np.ndarray = None              # (num_points, 3)
        self.point_indices: Dict[str, np.ndarray] = {}  # image_name -> [M,]

        # Set by _init_normalization:
        self.transform: np.ndarray = np.eye(4)          # (4, 4)

        # Set by _init_undistortion_maps:
        self.mapx_dict: Dict[int, np.ndarray] = {}
        self.mapy_dict: Dict[int, np.ndarray] = {}
        self.roi_undist_dict: Dict[int, list] = {}

        # Set by _init_scene_scale:
        self.scene_scale: float = 0.0

        # Set by _init_gaussians (only if cfg.gaussian_ckpt_path is set):
        self.gaussian_step: Optional[int] = None
        self.gaussian_means: Optional[np.ndarray] = None      # (num_gaussians, 3)
        self.gaussian_scales: Optional[np.ndarray] = None     # (num_gaussians, 3)
        self.gaussian_quats: Optional[np.ndarray] = None      # (num_gaussians, 4)
        self.gaussian_opacities: Optional[np.ndarray] = None  # (num_gaussians,)
        self.gaussian_sh0: Optional[np.ndarray] = None        # (num_gaussians, 1, 3)
        self.gaussian_shN: Optional[np.ndarray] = None        # (num_gaussians, K-1, 3)

        manager = self._init_scene_manager()

        self._init_cameras_and_extrinsics(manager)
        self._init_image_paths(manager)
        self._init_points3d(manager)
        self._init_normalization()
        self._rescale_intrinsics_to_actual_image_size()
        self._init_undistortion_maps()
        self._init_scene_scale()
        self._init_gaussians()

    def _init_scene_manager(self) -> SceneManager:
        colmap_dir = os.path.join(self.cfg.data_dir, "sparse/0/")
        if not os.path.exists(colmap_dir):
            colmap_dir = os.path.join(self.cfg.data_dir, "sparse")
        assert os.path.exists(colmap_dir), f"COLMAP directory {colmap_dir} does not exist."
        if self.cfg.colmap_json:
            return self._load_colmap_json(os.path.join(colmap_dir, "colmap.json"))

        manager = SceneManager(colmap_dir)
        manager.load_cameras()
        manager.load_images()
        manager.load_points3D()
        return manager

    @staticmethod
    def _load_colmap_json(path: str) -> SimpleNamespace:
        """A stand-in for `SceneManager` with the attributes `Parser` reads, from
        `scripts/018_colmap_to_json.py`'s output; cameras and images are pycolmap's
        own classes, so poses / intrinsics come out exactly as from the .bin files."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found (data.parser.colmap_json=true); "
                                    f"create it with scripts/018_colmap_to_json.py")
        with open(path) as f:
            model = json.load(f)
        cameras = OrderedDict(
            (int(camera_id), Camera(c["model_id"], c["width"], c["height"], tuple(c["params"])))
            for camera_id, c in model["cameras"].items()
        )
        images = OrderedDict()
        for im in model["images"]:
            images[im["image_id"]] = Image(im["name"], im["camera_id"], Quaternion(np.array(im["qvec"])), np.array(im["tvec"]))
        points = model["points3D"]
        ids = np.array(points["ids"], dtype=np.uint64)
        return SimpleNamespace(
            cameras=cameras,
            images=images,
            name_to_image_id={im.name: image_id for image_id, im in images.items()},
            points3D=np.array(points["xyz"], dtype=np.float64).reshape(-1, 3),
            point3D_colors=np.array(points["rgb"], dtype=np.uint8).reshape(-1, 3),
            point3D_errors=np.array(points["error"], dtype=np.float64),
            point3D_id_to_point3D_idx={point_id: i for i, point_id in enumerate(ids)},
            # No tracks: `_init_points3d` leaves `point_indices` empty.
            point3D_id_to_images={},
        )

    def _init_cameras_and_extrinsics(self, manager: SceneManager) -> None:
        """Extract extrinsics (world-to-camera) and per-camera intrinsics/distortion."""
        imdata = manager.images
        w2c_mats = []
        camera_ids = []
        Ks_dict = dict()
        params_dict = dict()
        imsize_dict = dict()  # width, height
        mask_dict = dict()
        bottom = np.array([0, 0, 0, 1]).reshape(1, 4)

        for k in imdata:
            im = imdata[k]
            rot = im.R()
            trans = im.tvec.reshape(3, 1)
            w2c = np.concatenate([np.concatenate([rot, trans], 1), bottom], axis=0)
            w2c_mats.append(w2c)

            camera_id = im.camera_id
            camera_ids.append(camera_id)

            cam = manager.cameras[camera_id]
            fx, fy, cx, cy = cam.fx, cam.fy, cam.cx, cam.cy
            K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
            K[:2, :] /= self.cfg.factor
            Ks_dict[camera_id] = K

            # Get distortion parameters.
            type_ = cam.camera_type
            if type_ == 0 or type_ == "SIMPLE_PINHOLE":
                params = np.empty(0, dtype=np.float32)
                camtype = "perspective"
            elif type_ == 1 or type_ == "PINHOLE":
                params = np.empty(0, dtype=np.float32)
                camtype = "perspective"
            if type_ == 2 or type_ == "SIMPLE_RADIAL":
                params = np.array([cam.k1, 0.0, 0.0, 0.0], dtype=np.float32)
                camtype = "perspective"
            elif type_ == 3 or type_ == "RADIAL":
                params = np.array([cam.k1, cam.k2, 0.0, 0.0], dtype=np.float32)
                camtype = "perspective"
            elif type_ == 4 or type_ == "OPENCV":
                params = np.array([cam.k1, cam.k2, cam.p1, cam.p2], dtype=np.float32)
                camtype = "perspective"
            elif type_ == 5 or type_ == "OPENCV_FISHEYE":
                params = np.array([cam.k1, cam.k2, cam.k3, cam.k4], dtype=np.float32)
                camtype = "fisheye"
            assert (
                camtype == "perspective" or camtype == "fisheye"
            ), f"Only perspective and fisheye cameras are supported, got {type_}"

            params_dict[camera_id] = params
            imsize_dict[camera_id] = (cam.width // self.cfg.factor, cam.height // self.cfg.factor)
            mask_dict[camera_id] = None
        print(f"[Parser] {len(imdata)} images, taken by {len(set(camera_ids))} cameras.")

        if len(imdata) == 0:
            raise ValueError("No images found in COLMAP.")

        if not (type_ == 0 or type_ == 1):
            print("Warning: COLMAP Camera is not PINHOLE. Images have distortion.")

        w2c_mats = np.stack(w2c_mats, axis=0)
        camtoworlds = np.linalg.inv(w2c_mats)

        # Image names from COLMAP. No need for permuting the poses according to image names anymore.
        image_names = [imdata[k].name for k in imdata]

        # Previous Nerf results were generated with images sorted by filename,
        # ensure metrics are reported on the same test set.
        inds = np.argsort(image_names)
        self.image_names = [image_names[i] for i in inds]
        self.camtoworlds = camtoworlds[inds]
        self.camera_ids = [camera_ids[i] for i in inds]
        self.Ks_dict = Ks_dict
        self.params_dict = params_dict
        self.imsize_dict = imsize_dict
        self.mask_dict = mask_dict
        
        # NB: `camtype` reflects the *last* camera seen above, matching the
        # upstream behavior this was refactored from (a single distortion
        # model is assumed for undistortion regardless of per-camera type).
        self.camtype = camtype

    def _init_image_paths(self, manager: SceneManager) -> None:
        if self.cfg.factor > 1 and not self.extconf["no_factor_suffix"]:
            image_dir_suffix = f"_{self.cfg.factor}"
        else:
            image_dir_suffix = ""
        colmap_image_dir = os.path.join(self.cfg.data_dir, "images")
        image_dir = os.path.join(self.cfg.data_dir, "images" + image_dir_suffix)
        if self.cfg.factor > 1 and not os.path.exists(colmap_image_dir) and os.path.exists(image_dir):
            # Only the downscaled images (DL3DV's gaussian_splat/images_4): they
            # carry COLMAP's file names, so map by name; nothing to pair by order.
            missing = [f for f in self.image_names if not os.path.exists(os.path.join(image_dir, f))]
            if missing:
                raise ValueError(f"{len(missing)} COLMAP images missing from {image_dir}, e.g. {missing[:3]}")
            self.image_paths = [os.path.join(image_dir, f) for f in self.image_names]
            return
        for d in [image_dir, colmap_image_dir]:
            if not os.path.exists(d):
                raise ValueError(f"Image folder {d} does not exist.")

        # Downsampled images may have different names vs images used for COLMAP,
        # so we need to map between the two sorted lists of files.
        colmap_files = sorted(_get_rel_paths(colmap_image_dir))
        image_files = sorted(_get_rel_paths(image_dir))
        if self.cfg.factor > 1 and os.path.splitext(image_files[0])[1].lower() == ".jpg":
            image_dir = _resize_image_folder(
                colmap_image_dir, image_dir + "_png", factor=self.cfg.factor
            )
            image_files = sorted(_get_rel_paths(image_dir))
        colmap_to_image = dict(zip(colmap_files, image_files))
        self.image_paths = [
            os.path.join(image_dir, colmap_to_image[f]) for f in self.image_names
        ]

    def _init_points3d(self, manager: SceneManager) -> None:
        """3D points and {image_name -> [point_idx]}."""
        self.points = manager.points3D.astype(np.float32)
        self.points_err = manager.point3D_errors.astype(np.float32)
        self.points_rgb = manager.point3D_colors.astype(np.uint8)

        point_indices = dict()
        image_id_to_name = {v: k for k, v in manager.name_to_image_id.items()}
        for point_id, data in manager.point3D_id_to_images.items():
            for image_id, _ in data:
                image_name = image_id_to_name[image_id]
                point_idx = manager.point3D_id_to_point3D_idx[point_id]
                point_indices.setdefault(image_name, []).append(point_idx)
        self.point_indices = {
            k: np.array(v).astype(np.int32) for k, v in point_indices.items()
        }

    def _init_normalization(self) -> None:
        if not self.cfg.normalize:
            self.transform = np.eye(4)
            return

        camtoworlds = self.camtoworlds
        points = self.points

        T1 = similarity_from_cameras(camtoworlds)
        camtoworlds = transform_cameras(T1, camtoworlds)
        points = transform_points(T1, points)

        T2 = align_principal_axes(points)
        camtoworlds = transform_cameras(T2, camtoworlds)
        points = transform_points(T2, points)

        transform = T2 @ T1

        # Fix for up side down. We assume more points towards the bottom of
        # the scene, which is true when the ground floor is visible.
        if np.median(points[:, 2]) > np.mean(points[:, 2]):
            # rotate 180 degrees around x axis such that z is flipped
            T3 = np.array(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, -1.0, 0.0, 0.0],
                    [0.0, 0.0, -1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            )
            camtoworlds = transform_cameras(T3, camtoworlds)
            points = transform_points(T3, points)
            transform = T3 @ transform

        self.camtoworlds = camtoworlds
        self.points = points
        self.transform = transform

    def _rescale_intrinsics_to_actual_image_size(self) -> None:
        """Load one image to check the size. In the case of the tanksandtemples
        dataset, the intrinsics stored in COLMAP correspond to 2x upsampled images."""
        actual_image = imageio.imread(self.image_paths[0])[..., :3]
        actual_height, actual_width = actual_image.shape[:2]
        # The image files' size. imsize_dict below can be 1 px short of it (int() of a
        # float ratio: 959 * 960 / 959 -> 959); kept as is for its existing users.
        self.image_hw = (actual_height, actual_width)
        colmap_width, colmap_height = self.imsize_dict[self.camera_ids[0]]
        s_height, s_width = actual_height / colmap_height, actual_width / colmap_width
        for camera_id, K in self.Ks_dict.items():
            K[0, :] *= s_width
            K[1, :] *= s_height
            self.Ks_dict[camera_id] = K
            width, height = self.imsize_dict[camera_id]
            self.imsize_dict[camera_id] = (int(width * s_width), int(height * s_height))

    def _init_undistortion_maps(self) -> None:
        for camera_id in self.params_dict.keys():
            params = self.params_dict[camera_id]
            if len(params) == 0:  # no distortion
                continue
            assert camera_id in self.Ks_dict, f"Missing K for camera {camera_id}"
            assert camera_id in self.params_dict, f"Missing params for camera {camera_id}"

            K = self.Ks_dict[camera_id]
            width, height = self.imsize_dict[camera_id]

            if self.camtype == "perspective":
                if self.cfg.undistort_crop:
                    K_undist, roi_undist = cv2.getOptimalNewCameraMatrix(
                        K, params, (width, height), 0
                    )
                else:
                    # Full frame, centred principal point (`ParserConfig.undistort_crop`).
                    K_undist = centered_undistort_K(K, params, width, height)
                    roi_undist = [0, 0, width, height]
                mapx, mapy = cv2.initUndistortRectifyMap(
                    K, params, None, K_undist, (width, height), cv2.CV_32FC1
                )
                mask = None
            elif self.camtype == "fisheye":
                fx = K[0, 0]
                fy = K[1, 1]
                cx = K[0, 2]
                cy = K[1, 2]
                grid_x, grid_y = np.meshgrid(
                    np.arange(width, dtype=np.float32),
                    np.arange(height, dtype=np.float32),
                    indexing="xy",
                )
                x1 = (grid_x - cx) / fx
                y1 = (grid_y - cy) / fy
                theta = np.sqrt(x1**2 + y1**2)
                r = (
                    1.0
                    + params[0] * theta**2
                    + params[1] * theta**4
                    + params[2] * theta**6
                    + params[3] * theta**8
                )
                mapx = (fx * x1 * r + width // 2).astype(np.float32)
                mapy = (fy * y1 * r + height // 2).astype(np.float32)

                # Use mask to define ROI
                mask = np.logical_and(
                    np.logical_and(mapx > 0, mapy > 0),
                    np.logical_and(mapx < width - 1, mapy < height - 1),
                )
                y_indices, x_indices = np.nonzero(mask)
                y_min, y_max = y_indices.min(), y_indices.max() + 1
                x_min, x_max = x_indices.min(), x_indices.max() + 1
                mask = mask[y_min:y_max, x_min:x_max]
                K_undist = K.copy()
                K_undist[0, 2] -= x_min
                K_undist[1, 2] -= y_min
                roi_undist = [x_min, y_min, x_max - x_min, y_max - y_min]
            else:
                assert_never(self.camtype)

            self.mapx_dict[camera_id] = mapx
            self.mapy_dict[camera_id] = mapy
            self.Ks_dict[camera_id] = K_undist
            self.roi_undist_dict[camera_id] = roi_undist
            if self.cfg.undistort_crop or self.camtype == "fisheye":
                self.imsize_dict[camera_id] = (roi_undist[2], roi_undist[3])
            # else: full frame, imsize unchanged (`ParserConfig.undistort_crop`)
            self.mask_dict[camera_id] = mask

    def _init_scene_scale(self) -> None:
        """Size of the scene, measured by the spread of the camera locations."""
        camera_locations = self.camtoworlds[:, :3, 3]
        scene_center = np.mean(camera_locations, axis=0)
        dists = np.linalg.norm(camera_locations - scene_center, axis=1)
        self.scene_scale = np.max(dists)

    def _init_gaussians(self) -> None:
        """Load reference Gaussian parameters from a simple_trainer.py checkpoint,
        e.g. `<result_dir>/ckpts/ckpt_<step>_rank0.pt`. No-op if not configured."""
        if self.cfg.gaussian_ckpt_path is None:
            return

        ckpt = torch.load(self.cfg.gaussian_ckpt_path, map_location="cpu", weights_only=True)
        splats = ckpt["splats"]
        self.gaussian_step = ckpt["step"]
        self.gaussian_means = splats["means"].numpy()
        self.gaussian_scales = splats["scales"].numpy()
        self.gaussian_quats = splats["quats"].numpy()
        self.gaussian_opacities = splats["opacities"].numpy()
        self.gaussian_sh0 = splats["sh0"].numpy()
        self.gaussian_shN = splats["shN"].numpy()


@dataclass
class DatasetConfig:
    """Config for `Dataset`, structured so it can be embedded in an OmegaConf tree."""

    split: str = "train"
    patch_size: Optional[int] = None
    load_depths: bool = False
    # False: no image is read; items carry `image_index` (the parser index, = the frame
    # of the scene's JPEG package) and `image_hw`, and the trainer decodes the image on
    # the GPU from the package (`data.image_source=pkg`).
    load_images: bool = True


class Dataset:
    """A simple dataset class."""

    def __init__(self, parser: Parser, cfg: DatasetConfig):
        self.parser = parser
        self.cfg = cfg
        if not cfg.load_images and cfg.patch_size is not None:
            raise ValueError("DatasetConfig.load_images=False does not support patch_size")
        indices = np.arange(len(self.parser.image_names))
        if cfg.split == "train":
            self.indices = indices[indices % self.parser.cfg.test_every != 0]
        else:
            self.indices = indices[indices % self.parser.cfg.test_every == 0]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item: int) -> Dict[str, Any]:
        index = self.indices[item]
        camera_id = self.parser.camera_ids[index]
        if not self.cfg.load_images:
            return self._item_without_image(item, index, camera_id)
        image = imageio.imread(self.parser.image_paths[index])[..., :3]
        K = self.parser.Ks_dict[camera_id].copy()  # undistorted K
        params = self.parser.params_dict[camera_id]
        camtoworlds = self.parser.camtoworlds[index]
        mask = self.parser.mask_dict[camera_id]

        # Images are distorted. Undistort them.
        if len(params) > 0:
            mapx, mapy = (
                self.parser.mapx_dict[camera_id],
                self.parser.mapy_dict[camera_id],
            )
            image = cv2.remap(image, mapx, mapy, cv2.INTER_LINEAR)
            if self.parser.cfg.undistort_crop or self.parser.camtype == "fisheye":
                x, y, w, h = self.parser.roi_undist_dict[camera_id]
                image = image[y : y + h, x : x + w]

            # Random crop
        if self.cfg.patch_size is not None:
            h, w = image.shape[:2]
            x = np.random.randint(0, max(w - self.cfg.patch_size, 1))
            y = np.random.randint(0, max(h - self.cfg.patch_size, 1))
            image = image[y : y + self.cfg.patch_size, x : x + self.cfg.patch_size]
            K[0, 2] -= x
            K[1, 2] -= y

        data = {
            "K":          torch.from_numpy(K).float(),
            "camtoworld": torch.from_numpy(camtoworlds).float(),
            "image":      torch.from_numpy(image).float(),
            "image_id":   item,  # the index of the image in the dataset
        }

        if mask is not None:
            data["mask"] = torch.from_numpy(mask).bool()

        if self.cfg.load_depths:
            # projected points to image plane to get depths
            worldtocams   = np.linalg.inv(camtoworlds)
            image_name    = self.parser.image_names[index]
            point_indices = self.parser.point_indices[image_name]
            points_world  = self.parser.points[point_indices]
            points_cam    = (worldtocams[:3, :3] @ points_world.T + worldtocams[:3, 3:4]).T
            points_proj   = (K @ points_cam.T).T
            points        = points_proj[:, :2] / points_proj[:, 2:3]  # (M, 2)
            depths        = points_cam[:, 2]  # (M,)

            # filter out points outside the image
            selector = (
                (points[:, 0] >= 0)
                & (points[:, 0] < image.shape[1])
                & (points[:, 1] >= 0)
                & (points[:, 1] < image.shape[0])
                & (depths > 0)
            )
            points = points[selector]
            depths = depths[selector]
            data["points"] = torch.from_numpy(points).float()
            data["depths"] = torch.from_numpy(depths).float()

        return data

    def _item_without_image(self, item, index, camera_id):
        """`load_images=False`: the camera only, plus the parser index and the image
        size (`parser.image_hw`, the image files' size; no crop) for the trainer's decode."""
        if self.cfg.load_depths:
            raise NotImplementedError("DatasetConfig.load_images=False with load_depths")
        if self.parser.cfg.undistort_crop or self.parser.camtype == "fisheye":
            raise NotImplementedError("DatasetConfig.load_images=False with an undistortion crop")
        height, width = self.parser.image_hw
        data = {
            "K":           torch.from_numpy(self.parser.Ks_dict[camera_id].copy()).float(),
            "camtoworld":  torch.from_numpy(self.parser.camtoworlds[index]).float(),
            "image_id":    item,
            "image_index": int(index),
            "image_hw":    (int(height), int(width)),
        }
        mask = self.parser.mask_dict[camera_id]
        if mask is not None:
            data["mask"] = torch.from_numpy(mask).bool()
        return data
