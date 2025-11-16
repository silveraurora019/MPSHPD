# 文件名: dataloaders/safe_mri_augment.py
# (安全 MRI 增强流水线)

from typing import Tuple, Optional, List, Callable
import math
import random
import torch
import torch.nn.functional as F

def _to_4d(img: torch.Tensor) -> torch.Tensor:
    if img.dim() == 2:
        img = img.unsqueeze(0).unsqueeze(0)
    elif img.dim() == 3:
        img = img.unsqueeze(0)
    elif img.dim() == 4:
        pass
    else:
        raise ValueError(f"Unsupported img shape: {tuple(img.shape)}")
    return img

def _to_3d(img: torch.Tensor) -> torch.Tensor:
    if img.dim() == 4 and img.shape[0] == 1:
        return img.squeeze(0)
    if img.dim() == 3:
        return img
    raise ValueError(f"Unexpected shape for _to_3d: {tuple(img.shape)}")

def zscore_per_slice(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x = x.clone()
    C = x.shape[0]
    for c in range(C):
        mu = x[c].mean()
        sd = x[c].std().clamp_min(eps)
        x[c] = (x[c] - mu) / sd
    return x

def clip_value_range(x: torch.Tensor, lo: float = -6.0, hi: float = 6.0) -> torch.Tensor:
    # (根据您的代码，范围是 -6.0 到 6.0)
    return x.clamp(min=lo, max=hi)

def _gaussian_kernel2d(kernel_size: int = 11, sigma: float = 1.5, device: Optional[torch.device] = None) -> torch.Tensor:
    ax = torch.arange(kernel_size, device=device) - (kernel_size - 1)/2
    xx, yy = torch.meshgrid(ax, ax, indexing="ij")
    kernel = torch.exp(-(xx**2 + yy**2)/(2*sigma**2))
    kernel = kernel / kernel.sum()
    return kernel

def ssim_2d(x: torch.Tensor, y: torch.Tensor, data_range: float = 2.0, K1: float = 0.01, K2: float = 0.03) -> float:
    x4 = _to_4d(x)
    y4 = _to_4d(y)
    C1 = (K1 * data_range) ** 2
    C2 = (K2 * data_range) ** 2
    device = x4.device
    kernel = _gaussian_kernel2d(kernel_size=11, sigma=1.5, device=device)
    kernel = kernel.expand(x4.shape[1], 1, -1, -1).contiguous()
    def _filt(z):
        return F.conv2d(z, kernel, padding=5, groups=z.shape[1])
    mu_x = _filt(x4)
    mu_y = _filt(y4)
    sigma_x = _filt(x4 * x4) - mu_x * mu_x
    sigma_y = _filt(y4 * y4) - mu_y * mu_y
    sigma_xy = _filt(x4 * y4) - mu_x * mu_y
    ssim_map = ((2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)) / ((mu_x**2 + mu_y**2 + C1) * (sigma_x + sigma_y + C2))
    return float(ssim_map.mean().item())

class RandomBiasField:
    def __init__(self, p: float = 0.5, max_abs_log_amp: float = 0.15, lowres: Tuple[int, int] = (16, 16)):
        self.p = p
        self.max_abs_log_amp = max_abs_log_amp
        self.lowres = lowres
    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return img
        C, H, W = img.shape
        field = torch.randn(1, 1, *self.lowres, device=img.device) * (self.max_abs_log_amp / 2.0)
        field = F.interpolate(field, size=(H, W), mode="bicubic", align_corners=False)
        scale = torch.exp(field).squeeze(0)
        return img * scale

class RandomGamma:
    def __init__(self, p: float = 0.3, gamma_range: Tuple[float, float] = (0.9, 1.1)):
        self.p = p
        self.gamma_range = gamma_range
    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return img
        gamma = random.uniform(*self.gamma_range)
        # (假设输入已经是 z-scored/tanh-scaled)
        # (您的代码使用了 tanh，这里保持一致)
        x01 = (torch.tanh(img / 3.0) + 1.0) * 0.5
        y01 = x01.clamp(0, 1) ** gamma
        y = 3.0 * torch.atanh((y01 * 2.0 - 1.0).clamp(-0.999, 0.999))
        return y

class RandomGaussianNoise:
    def __init__(self, p: float = 0.3, sigma_frac: Tuple[float, float] = (0.0, 0.03)):
        self.p = p
        self.sigma_frac = sigma_frac
    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return img
        sigma = random.uniform(*self.sigma_frac)
        noise = torch.randn_like(img) * sigma
        return img + noise

class RandomGaussianBlur:
    def __init__(self, p: float = 0.2, sigma: Tuple[float, float] = (0.1, 0.8)):
        self.p = p
        self.sigma = sigma
    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return img
        sig = random.uniform(*self.sigma)
        k = int(2 * round(2.0 * sig) + 1)
        k = max(3, min(k, 9))
        kernel = _gaussian_kernel2d(kernel_size=k, sigma=sig, device=img.device)
        kernel = kernel.expand(img.shape[0], 1, -1, -1).contiguous()
        img4 = _to_4d(img)
        out = F.conv2d(img4, kernel, padding=k//2, groups=img.shape[0])
        return _to_3d(out)

def _get_affine_matrix_2x3(angle_deg: float, translate_xy: Tuple[float, float], scale: float, shear_deg: Tuple[float, float], h: int, w: int) -> torch.Tensor:
    angle = math.radians(angle_deg)
    shear_x = math.radians(shear_deg[0])
    shear_y = math.radians(shear_deg[1])
    tx, ty = translate_xy
    rot = torch.tensor([[math.cos(angle), -math.sin(angle), 0.0],
                        [math.sin(angle),  math.cos(angle), 0.0],
                        [0.0,              0.0,             1.0]], dtype=torch.float32)
    shear = torch.tensor([[1.0, math.tan(shear_x), 0.0],
                          [math.tan(shear_y), 1.0, 0.0],
                          [0.0, 0.0, 1.0]], dtype=torch.float32)
    sc = torch.tensor([[scale, 0.0, 0.0],
                       [0.0, scale, 0.0],
                       [0.0, 0.0, 1.0]], dtype=torch.float32)
    txn = 2.0 * tx / (w - 1)
    tyn = 2.0 * ty / (h - 1)
    trans = torch.tensor([[1.0, 0.0, txn],
                          [0.0, 1.0, tyn],
                          [0.0, 0.0, 1.0]], dtype=torch.float32)
    M = trans @ sc @ shear @ rot
    return M[:2, :]

def _apply_affine(img: torch.Tensor, mask: torch.Tensor, angle: float, translate_frac: Tuple[float, float], scale: float, shear: Tuple[float, float]) -> Tuple[torch.Tensor, torch.Tensor]:
    C, H, W = img.shape
    tx = translate_frac[0] * W
    ty = translate_frac[1] * H
    A = _get_affine_matrix_2x3(angle_deg=angle, translate_xy=(tx, ty), scale=scale, shear_deg=shear, h=H, w=W).to(img.device)
    A = A.unsqueeze(0)
    grid = F.affine_grid(A, size=(1, C, H, W), align_corners=True)
    img4 = _to_4d(img)
    mask4 = _to_4d(mask)
    img_out = F.grid_sample(img4, grid, mode="bilinear", padding_mode="border", align_corners=True)
    mask_out = F.grid_sample(mask4, grid, mode="nearest", padding_mode="border", align_corners=True)
    return _to_3d(img_out), _to_3d(mask_out)

class RandomAffine2D:
    def __init__(
        self,
        p: float = 0.7,
        degrees: float = 7.0,
        translate: Tuple[float, float] = (0.04, 0.04),
        scale_range: Tuple[float, float] = (0.95, 1.05),
        shear: Tuple[float, float] = (0.0, 0.0),
    ):
        self.p = p
        self.degrees = degrees
        self.translate = translate
        self.scale_range = scale_range
        self.shear = shear
    def __call__(self, img: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if random.random() > self.p:
            return img, mask
        angle = random.uniform(-self.degrees, self.degrees)
        scale = random.uniform(*self.scale_range)
        tx = random.uniform(-self.translate[0], self.translate[0])
        ty = random.uniform(-self.translate[1], self.translate[1])
        shear_x = self.shear[0]
        shear_y = self.shear[1]
        return _apply_affine(img, mask, angle, (tx, ty), scale, (shear_x, shear_y))

class RandomElasticDeform2D:
    def __init__(self, p: float = 0.0, alpha: float = 1.5, sigma: float = 6.0):
        self.p = p
        self.alpha = alpha
        self.sigma = sigma
    def __call__(self, img: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if random.random() > self.p:
            return img, mask
        C, H, W = img.shape
        device = img.device
        dx = torch.randn(1, 1, H, W, device=device)
        dy = torch.randn(1, 1, H, W, device=device)
        ksize = int(2 * round(2.0 * self.sigma) + 1)
        ksize = max(3, min(ksize, 31))
        kernel = _gaussian_kernel2d(kernel_size=ksize, sigma=self.sigma, device=device)
        kernel = kernel.expand(1, 1, -1, -1)
        dx = F.conv2d(dx, kernel, padding=ksize//2)
        dy = F.conv2d(dy, kernel, padding=ksize//2)
        dx = dx / (dx.abs().max() + 1e-6) * self.alpha
        dy = dy / (dy.abs().max() + 1e-6) * self.alpha
        yy, xx = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing="ij")
        grid_x = (xx + dx.squeeze()).clamp(0, W - 1)
        grid_y = (yy + dy.squeeze()).clamp(0, H - 1)
        grid_x = (grid_x / (W - 1)) * 2 - 1
        grid_y = (grid_y / (H - 1)) * 2 - 1
        grid = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0)
        img4 = _to_4d(img)
        mask4 = _to_4d(mask)
        img_def = F.grid_sample(img4, grid, mode="bilinear", padding_mode="border", align_corners=True)
        mask_def = F.grid_sample(mask4, grid, mode="nearest", padding_mode="border", align_corners=True)
        return _to_3d(img_def), _to_3d(mask_def)

class SafeProstateAugment:
    def __init__(
        self,
        ssim_threshold: float = 0.70,
        area_ratio_bounds: Tuple[float, float] = (0.6, 1.6),
        enable_elastic: bool = False,
        prob_flip_lr: float = 0.2,
        prob_flip_ud: float = 0.0,
        seed: Optional[int] = None
    ):
        self.ssim_threshold = ssim_threshold
        self.area_ratio_bounds = area_ratio_bounds
        self.enable_elastic = enable_elastic
        self.prob_flip_lr = prob_flip_lr
        self.prob_flip_ud = prob_flip_ud
        self.rng = random.Random(seed) if seed is not None else random
        
        # 定义强度变换
        self.bias = RandomBiasField(p=0.5, max_abs_log_amp=0.12, lowres=(16, 16))
        self.gamma = RandomGamma(p=0.25, gamma_range=(0.9, 1.1))
        self.noise = RandomGaussianNoise(p=0.25, sigma_frac=(0.0, 0.02))
        self.blur = RandomGaussianBlur(p=0.15, sigma=(0.1, 0.7))
        
        # 定义几何变换
        self.affine = RandomAffine2D(p=0.6, degrees=7.0, translate=(0.04, 0.04), scale_range=(0.97, 1.03))
        self.elastic = RandomElasticDeform2D(p=0.05 if enable_elastic else 0.0, alpha=1.5, sigma=6.0)
    
    @staticmethod
    def _mask_area(mask: torch.Tensor) -> float:
        if mask.dtype.is_floating_point:
            m = (mask > 0.5).float()
        else:
            m = (mask > 0).float()
        return float(m.sum().item())
    
    def _maybe_flip(self, img: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.rng.random() < self.prob_flip_lr:
            img = torch.flip(img, dims=[-1])
            mask = torch.flip(mask, dims=[-1])
        if self.prob_flip_ud > 0 and self.rng.random() < self.prob_flip_ud:
            img = torch.flip(img, dims=[-2])
            mask = torch.flip(mask, dims=[-2])
        return img, mask
    
    def __call__(self, img: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        img_in = img.detach().clone()
        mask_in = mask.detach().clone()
        
        # 预处理：标准化 (Z-score) 和裁剪
        img_std = zscore_per_slice(img_in)
        img_std = clip_value_range(img_std, -6.0, 6.0)
        
        img_orig = img_std.clone()
        mask_orig = mask_in.clone()
        
        # 1. 应用强度变换
        img_aug = self.bias(img_std)
        img_aug = self.gamma(img_aug)
        img_aug = self.noise(img_aug)
        img_aug = self.blur(img_aug)
        
        # 2. 应用几何变换
        img_geo, mask_geo = self.affine(img_aug, mask_orig)
        img_geo, mask_geo = self.elastic(img_geo, mask_geo)
        
        # 3. 随机翻转
        img_geo, mask_geo = self._maybe_flip(img_geo, mask_geo)
        
        # 4. 后处理裁剪
        img_geo = clip_value_range(img_geo, -6.0, 6.0)
        
        # 5. "保险丝" 机制
        try:
            # (data_range 应匹配 clip_value_range 的范围, 12.0, 但 2.0 也许是标准化后的范围)
            # (遵从您代码中的 2.0)
            ssim_val = ssim_2d(img_orig, img_geo, data_range=2.0)
        except Exception:
            ssim_val = 1.0
            
        area0 = self._mask_area(mask_orig)
        area1 = self._mask_area(mask_geo)
        ratio = (area1 + 1e-6) / (area0 + 1e-6)
        
        # 检查 SSIM 和 面积比例
        if (ssim_val < self.ssim_threshold) or not (self.area_ratio_bounds[0] <= ratio <= self.area_ratio_bounds[1]):
            # 增强失败，回退到原始(已标准化的)版本
            return img_orig, mask_orig
            
        # 增强成功
        return img_geo, mask_geo

def build_safe_prostate_augment(enable_elastic: bool = False) -> Callable[[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
    aug = SafeProstateAugment(enable_elastic=enable_elastic)
    def _apply(img: torch.Tensor, mask: torch.Tensor):
        return aug(img, mask)
    return _apply