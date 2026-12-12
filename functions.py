#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
from scipy.signal import fftconvolve
import matplotlib.pyplot as plt
from scipy.fft import fft, ifft
from scipy.interpolate import interp1d
from tqdm import tqdm
from scipy import signal
from scipy.fft import fft, fftfreq
from scipy.special import kv
from numpy.polynomial.legendre import leggauss
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter
from matplotlib import colors
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from skimage.measure import marching_cubes # pip install scikit-image
from matplotlib import cm, colors


# In[2]:


#CROSS CORRELATION FUNCTION
def cross_corr(trace01, trace02,maxlag,padlen):
    lentrace   = len(trace01)
    #tapering
    taper = signal.windows.tukey(lentrace,alpha=0.25)
    trace01 = taper*(trace01-np.mean(trace01))
    trace02 = taper*(trace02-np.mean(trace02))
    goodnumber = int(maxlag+lentrace)
    #trace processing and fft computation
    tr2 = np.zeros(goodnumber+padlen)
    tr2[0:lentrace] = trace02
    tr2 = fft(tr2,overwrite_x=True)
    tr2.imag *= -1
    tr1 = np.zeros(goodnumber+padlen)
    tr1[maxlag:int(maxlag+lentrace)]= trace01
    tr1 = fft(tr1,overwrite_x=True)
    #crosscorrelation
    tr2 = (tr1 * tr2) / sum(np.absolute(tr1) * np.absolute(tr2))
    tr2[np.isnan(tr2)] = 0.0+0.0j;
    tr2[np.isinf(tr2)] = 0.0+0.0j;
    return (ifft(tr2,overwrite_x=True)[0:2*maxlag+1].real)

#CROSS CORRELATION FUNCTION
def fft0_(trk,step,pad):
    trk = np.pad(trk, (0, pad), mode='constant')
    N = len(trk)
    xf = fftfreq(N, step)[:N//2]
    yf = fft(trk)
    yf = 2.0/N * np.abs(yf[0:N//2])
    return xf,yf

#KERNEL FUNCTION
def kernel(size=20, kernel="gaussian", l=1.0, dx=1.0, angles=None):
    if dx <= 0:
        raise ValueError("dx should be > 0")

    # l can be scalar or triple
    if np.isscalar(l):
        lx = ly = lz = float(l)
    else:
        try:
            lx, ly, lz = [float(v) for v in l]
        except Exception as e:
            raise ValueError("l must be scalar or a sequence (lx, ly, lz)") from e

    if lx <= 0 or ly <= 0 or lz <= 0:
        raise ValueError("l must be > 0")

    # GRID DEFINITION
    ax = np.arange(-size//2 + 1., size//2 + 1.) * dx
    xx, yy, zz = np.meshgrid(ax, ax, ax, indexing='ij')

    # OPTIONAL ROTATION:
    if angles is not None:
        try:
            alpha, beta, gamma = [float(a) for a in angles]  # radiant
        except Exception as e:
            raise ValueError("angles must be a triple (alpha, beta, gamma) in radiant") from e

        # Matrici di rotazione (Rx, Ry, Rz)
        ca, sa = np.cos(alpha), np.sin(alpha)
        cb, sb = np.cos(beta),  np.sin(beta)
        cg, sg = np.cos(gamma), np.sin(gamma)

        Rx = np.array([[1, 0, 0],
                       [0, ca, -sa],
                       [0, sa,  ca]], dtype=np.float64)
        Ry = np.array([[ cb, 0, sb],
                       [  0, 1,  0],
                       [-sb, 0, cb]], dtype=np.float64)
        Rz = np.array([[cg, -sg, 0],
                       [sg,  cg, 0],
                       [ 0,   0, 1]], dtype=np.float64)

        R = Rx @ Ry @ Rz  # Rx, Ry, Rz

        # Rotation
        X = R.T @ np.stack([xx, yy, zz], axis=0).reshape(3, -1)
        xr, yr, zr = X[0].reshape(xx.shape), X[1].reshape(yy.shape), X[2].reshape(zz.shape)
    else:
        xr, yr, zr = xx, yy, zz

    q2 = (xr / lx)**2 + (yr / ly)**2 + (zr / lz)**2
    q = np.sqrt(q2) + 1e-8

    # kernels definition
    kname = str(kernel).lower()
    if kname == "gaussian":
        g = np.exp(-0.5 * q2)
    elif kname == "exponential":
        g = np.exp(-q)
    elif kname == "von_karman":
        g = (q2 + 1.0)**(-5.0 / 6.0)
    else:
        raise ValueError(f"Kernel '{kernel}' unknown")

    # Normalization
    g /= g.sum()
    return g.astype(np.float32), ax

# FUNCTION TO CHECK THE FILTER SIZE AND INTERPOLATION ORDER
def check_medium(l,dx,element_interpolation_order,size):
    t = l/(dx/element_interpolation_order)
    if t<4:
        print("Increase the correlation length or decrease de element size!")
        return
    if size/t> 3:
        print("You may want to decrease the filter size!")
        return
    if size/t< 1.5:
        print("Increase the filter size!")
        return
    else:
        print("Your model looks good!")
    return

# FUNCTION FOR COMPUTING THEORETICAL SPECTRA
def spectrum_ACF(ACF_type, dx,l, N=4096):
    ACF_type = str(ACF_type).strip().lower()
    if ACF_type == 'gaussian':
        f = np.fft.fftshift(np.fft.fftfreq(N, d=dx))
        x = (np.arange(N) - N//2) * dx
        y = np.exp(-0.5 * (x / l)**2)
        k2 = np.pi *2* f
        Y_theory_k = np.sqrt(2*np.pi) * l * np.exp(-0.5 * (l * k2)**2)
        return k2,Y_theory_k**2
    if ACF_type == 'exponential':
        f = np.fft.fftshift(np.fft.fftfreq(N, d=dx))
        x = (np.arange(N) - N//2) * dx
        y = np.exp(-np.abs(x) / l)                     
        k2 = 2 * np.pi * f
        Y_theory_k = (2 * l) / (1 + (l * k2)**2)        
        return k2, Y_theory_k**2  

# FUNCTION FOR COMPUTING THEORETICAL ACF IN SPACE
def ACF_plot(ACF_type,l_theo,x):
    ACF_type = str(ACF_type).strip().lower()
    if ACF_type == 'gaussian':
        y_t = np.exp(-0.5 * ( x/(np.sqrt(2)*l_theo))**2)
        return y_t
    if ACF_type == 'exponential':
        y_t = np.exp(-np.abs(x) / l_theo)*(1+x/l_theo)
        return y_t

# FUNCTION TO DEFINE GLL POINTS 
def gll_points(N, domain='01'):
    if N < 2:
        raise ValueError("N must be >= 2")
    if N == 2:
        xi = np.array([-1.0, 1.0])
    else:
        xi_int, _ = leggauss(N - 1)      
        xi = np.concatenate(([-1.0], np.sort(xi_int), [1.0]))
    if domain == '-11':
        return xi
    return 0.5 * (xi + 1.0)                # [0,1]

# FUNCTION TO GENERATE THE GLOBAL GLL MATRIX
def gll_axis(nelem, Dx, N, closed=True):
    xloc = gll_points(N)                   # [0,1]
    if closed:
        chunks = [(i*Dx) + Dx * xloc[:-1] for i in range(nelem)]  # EXCLUDE RIGHT NODE
        chunks.append(np.array([nelem * Dx]))                      # ADD LAST ONE
        return np.concatenate(chunks)
    else:
        return np.concatenate([(i*Dx) + Dx * xloc for i in range(nelem)])

# FUNCTION TO INTERPOLATE THE REGULARLY SPACED MATRIX AT THE GLL POINTS
def _interp_block(interp, gx, gy, gz, i0, i1, ny, nz, out_dtype):
    bx = gx[i0:i1]                      
    # 2D grid for (y,z) in order 'ij' → shape (ny, nz)
    GY, GZ = np.meshgrid(gy, gz, indexing='ij')
    # Flatten in C order
    Gy = GY.ravel(order='C')
    Gz = GZ.ravel(order='C')
    # Build (x,y,z)
    X = np.repeat(bx, ny * nz)
    Y = np.tile(Gy, len(bx))
    Z = np.tile(Gz, len(bx))
    pts = np.column_stack([X, Y, Z])    
    vals = interp(pts).astype(out_dtype, copy=False)
    return i0, i1, vals.reshape((i1 - i0, ny, nz), order='C')



def camus():
    art = (Path(__file__).parent / "camus.txt").read_text(encoding="utf-8")
    print(art, flush=True)
    
# FUNCTION TO INTERPOLATE THE REGULARLY SPACED MATRIX AT THE GLL POINTS WITH PARALLEL COMPUTATION
def interp_to_axes_3d_blocks_parallel(
    A, dx, dy, dz, gx, gy, gz,
    method='linear', fill_value=np.nan,
    order='xyz', block_size=1,
    out_dtype=np.float16, work_dtype=np.float32,
    max_workers=None,
    return_order='xyz',   #
):
    # mappa lettere->asse logico
    axes_map = {'x': 0, 'y': 1, 'z': 2}

    # order = ordine degli assi IN A (es: 'zxy' => A.shape = (Nz,Nx,Ny))
    in_axes = [axes_map[c] for c in order]         
    inv = np.argsort(in_axes)                      

    A = np.asarray(A)

    
    if list(in_axes) != [0, 1, 2]:
        A_xyz = np.transpose(A, axes=inv)
    else:
        A_xyz = A

    A_xyz = np.ascontiguousarray(A_xyz).astype(out_dtype, copy=False)

    Nx, Ny, Nz = A_xyz.shape  # ora sono davvero x,y,z
    x = np.linspace(0, (Nx - 1) * dx, Nx, dtype=work_dtype)
    y = np.linspace(0, (Ny - 1) * dy, Ny, dtype=work_dtype)
    z = np.linspace(0, (Nz - 1) * dz, Nz, dtype=work_dtype)

    interp = RegularGridInterpolator(
        (x, y, z), A_xyz, method=method, bounds_error=False, fill_value=fill_value
    )

    gx = np.asarray(gx, dtype=work_dtype)
    gy = np.asarray(gy, dtype=work_dtype)
    gz = np.asarray(gz, dtype=work_dtype)

    out_xyz = np.empty((len(gx), len(gy), len(gz)), dtype=out_dtype)
    ny, nz = len(gy), len(gz)

    if max_workers is None:
        max_workers = os.cpu_count() or 4

    steps = list(range(0, len(gx), block_size))
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [
            ex.submit(_interp_block, interp, gx, gy, gz,
                      i0, min(i0 + block_size, len(gx)),
                      ny, nz, out_dtype)
            for i0 in steps
        ]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Parallel interp"):
            i0, i1, block = fut.result()
            out_xyz[i0:i1, :, :] = block
    print(r"""

    +-------------------------------------------------------------------------+
    | .    *     .      .     (o)     .      .      *      .      .     o   . |
    |   .     .     .      .       .      .     .       .      .     .     .  |
    | o    .     .     *      .       .     .      .    .---.     .     *   . |
    |   .     .    .      .      .      *      .     . ( @@@ )  .    .     .  |
    | .    .     (O)    .     .      .      .     .     '---'     .     .   o |
    |   *     .      .     .      o      .     *      .       .      *    .   |
    | .    .     .      .     .      .      .      .      (o)     .     .   . |
    |   .     .     *      .     .      .      .      .        .     .    O   |
    | o    .     .      .     .     .---.      .      *     .     .     .   . |
    |   .     *      .     .     . ( @@@ )  .      .     .     .     *     .  |
    | .    .      .     o     .     '---'      .      .     .     (o)    .  . |
    |   .     .     .      .     .       .      *      .     .        .    .  |
    | .    .    (o)     .     *      .      .       .     o     .      .   *  |
    |   *     .      .     .      .      .     .---.    .     .     .     .   |
    | .    .     .      .     o      .      . ( @@@ ) .    .     (O)    .   . |
    |   .     .    (O)     .      .     *      '---'    .     *      .     o  |
    | o    .     .      .     .      .      .       .     .      .     .    . |
    |   .     *      .     .     *      .      o      .     *      .     *    |
    | .    .      .     o     .      .     (o)     .     .      .     o    .  |
    |   *     .      .     .      *      .      .      .     *      .     .   |
    +-------------------------------------------------------------------------+
                      Thank you for making me heterogeneous!
    """)
    if return_order != 'xyz':
        out_order_axes = [axes_map[c] for c in return_order] 
        out = np.transpose(out_xyz, axes=out_order_axes)
        return out
    return out_xyz

# TRIM FINAL GRID TO HAVE EXACT NUMBER OF POINTS
def trim_gll_axis_to_length(x_global, Dx, L_target, N):
    # Maximum number of points in L_target
    nelem = int(L_target // Dx)
    if nelem < 1:
        return np.array([x_global[0]])
    # GLL points in nelem
    npts = nelem * (N - 1) + 1
    npts = min(npts, len(x_global))
    return x_global[:npts].copy()


# In[3]:


# SUPPORT FUNCTION FOR TAPERING
def _halfcos(n, reverse=False):
    if n <= 0:
        return np.zeros(0, float)
    i = np.arange(n, dtype=float)
    s = 0.5 * (1 - np.cos(np.pi * (i + 1) / (n + 1)))  # 0→1 (mezzo-coseno rialzato)
    return s[::-1] if reverse else s

# FUNCTION TO MERGE DIFFERENT AREAS
def pou_axis_windows(N, nb, overlap):
    core = N // nb                 # core amplitude
    step = core
    w_all = [np.zeros(N, float) for _ in range(nb)]

    for i in range(nb):
        x0 = i * step
        x1 = N if i == nb-1 else (i+1) * step
        L  = x1 - x0

        # OVERLAP LENGTH
        olL = min(overlap, x0 - max(0, x0 - overlap))
        olR = min(overlap, min(N, x1 + overlap) - x1)

        # SUPPORT BETWEEN BLOCKS
        X0 = max(0, x0 - overlap)
        X1 = min(N, x1 + overlap)

        w = np.zeros(X1 - X0, float)

        # LEFT BOUND
        if i > 0 and olL > 0:
            w[:olL] = _halfcos(olL, reverse=False)      # 0→1
        else:
            w[:olL] = 1.0

        # CORE
        w[olL:olL+L] = 1.0

        # RIGHT BOUND
        if i < nb-1 and olR > 0:
            w[olL+L:olL+L+olR] = _halfcos(olR, reverse=True)  # 1→0
        else:
            w[olL+L:olL+L+olR] = 1.0

        w_all[i][X0:X1] = w

    # NORMALIZATION
    Wsum = np.sum(w_all, axis=0)
    Wsum[Wsum == 0] = 1.0
    for i in range(nb):
        w_all[i] /= Wsum
    return w_all


# MEDIUM FILTERING IN SUBDOMAINS
def filter_volume_by_blocks_multi_acf_pou(
    matrix,                  # (Nx,Ny,Nz)
    nbx, nby, nbz,           # # NUMBER OF BLOCKS (ex. 2,2,2)
    block_params,            # {(ix,iy,iz): {"type","l","dx","size"}}
    overlap_frac=0.25,       # overlap fraction (0..0.5)
    edge_pad_mode='reflect', # padding at the edges
    sigma_target=None        # if float normalize to obtain a certain std of the grid parameter (i.e. velocity fluctuation)
):
    Nx, Ny, Nz = matrix.shape
    # taglie core
    cx = Nx // nbx
    cy = Ny // nby
    cz = Nz // nbz
    ox = int(round(cx * overlap_frac))
    oy = int(round(cy * overlap_frac))
    oz = int(round(cz * overlap_frac))

    # half-kernel for padding
    max_k = 0
    for p in block_params.values():
        s = int(p.get("size", 21))
        if s % 2 == 0: s += 1
        max_k = max(max_k, s)
        p["_size_odd"] = s  
    hx = hy = hz = max_k // 2

    # pad volume
    if edge_pad_mode:
        P = np.pad(matrix, ((hx,hx),(hy,hy),(hz,hz)), mode=edge_pad_mode).astype(float, copy=False)
        offx, offy, offz = hx, hy, hz
    else:
        P = matrix.astype(float, copy=False)
        offx = offy = offz = 0

    # PRECOMPUTE
    wx_all = pou_axis_windows(Nx, nbx, ox)
    wy_all = pou_axis_windows(Ny, nby, oy)
    wz_all = pou_axis_windows(Nz, nbz, oz)

    out = np.zeros_like(matrix, dtype=float)

    for ix in range(nbx):
        for iy in range(nby):
            for iz in range(nbz):
                # core block in global index
                x0 = ix * cx; x1 = Nx if ix == nbx-1 else (ix+1)*cx
                y0 = iy * cy; y1 = Ny if iy == nby-1 else (iy+1)*cy
                z0 = iz * cz; z1 = Nz if iz == nbz-1 else (iz+1)*cz

                # extention with overlap
                X0 = max(0, x0 - ox); X1 = min(Nx, x1 + ox)
                Y0 = max(0, y0 - oy); Y1 = min(Ny, y1 + oy)
                Z0 = max(0, z0 - oz); Z1 = min(Nz, z1 + oz)

                # block extraction from padded volume
                block = P[X0+offx:X1+offx, Y0+offy:Y1+offy, Z0+offz:Z1+offz]

                # block kernel definition
                params = block_params[(ix, iy, iz)]
                ktype  = params["type"]
                lparam = params["l"]                             
                (lx, ly, lz), l_eff = _as_l_tuple(lparam)        
                dxval  = float(params.get("dx", 1.0))
                ksize  = params["_size_odd"]

                # rotation
                angles = params.get("angles", (0.0, 0.0, 0.0))

                # kernel computation
                ker, _ = kernel(size=ksize, kernel=ktype, l=lparam, dx=dxval, angles=angles)

                # convolution
                fblock = fftconvolve(block, ker, mode='same')
                fblock = (fblock -  np.mean(fblock)) / np.std(fblock)
                # 3D window
                Wx = wx_all[ix][X0:X1][:, None, None]
                Wy = wy_all[iy][Y0:Y1][None, :, None]
                Wz = wz_all[iz][Z0:Z1][None, None, :]
                W  = Wx * Wy * Wz    # shape = fblock.shape

                out[X0:X1, Y0:Y1, Z0:Z1] += fblock * W


    return out.astype(matrix.dtype, copy=False)

def _as_l_tuple(l):
    if np.isscalar(l):
        lx = ly = lz = float(l)
    else:
        if len(l) != 3:
            raise ValueError("l must be float or (lx, ly, lz)")
        lx, ly, lz = map(float, l)
        if lx <= 0 or ly <= 0 or lz <= 0:
            raise ValueError("All values must be > 0")
    l_eff = (lx * ly * lz) ** (1.0 / 3.0)
    return (lx, ly, lz), l_eff

# FUNCTION TO EXPAND 3D BLOCK MAP INTO VOXEL BASED MASK
def expand_block_map_to_voxels(block_map, Nx, Ny, Nz):
    nbx, nby, nbz = block_map.shape
    cx, cy, cz = Nx // nbx, Ny // nby, Nz // nbz
    mask = np.zeros((Nx, Ny, Nz), dtype=np.uint8)
    for ix in range(nbx):
        x0, x1 = ix*cx, (Nx if ix==nbx-1 else (ix+1)*cx)
        for iy in range(nby):
            y0, y1 = iy*cy, (Ny if iy==nby-1 else (iy+1)*cy)
            for iz in range(nbz):
                z0, z1 = iz*cz, (Nz if iz==nbz-1 else (iz+1)*cz)
                val = 1 if block_map[ix,iy,iz] == 1 else 0
                mask[x0:x1, y0:y1, z0:z1] = val
    return mask

