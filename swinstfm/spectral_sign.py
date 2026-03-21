import os
import numpy as np
import matplotlib.pyplot as plt
import rasterio

MASK_PATH  = '/Users/sharo2/Downloads/projects/cia/data/CIA/Mask_irrig/cia_irrig_mask'
LAN_DIR    = '/Users/sharo2/Downloads/projects/cia/CIA_npy/landsat'
FUSED_DIR  = '/Users/sharo2/Downloads/projects/swinmod/swinstfm/fusedimg'
SAVE_DIR   = '/Users/sharo2/Downloads/projects/swinmod/swinstfm/spectral_plots'

DATES      = ['2002_108_18apr', '2002_117_27apr', '2002_124_04may']
SHIFTS     = [0, 8, 15]
BAND_NAMES = ['Band 1\n(Blue)', 'Band 2\n(Green)', 'Band 3\n(Red)', 
              'Band 4\n(NIR)', 'Band 5\n(SWIR1)', 'Band 6\n(SWIR2)']
CLASSES    = {0: 'Non-irrigated', 1: 'Irrigated'}
COLORS     = {'GT': 'black', 'shift0px': '#1D9E75', 'shift8px': '#BA7517', 'shift15px': '#A32D2D'}
LINESTYLE  = {'GT': '-', 'shift0px': '--', 'shift8px': '-.', 'shift15px': ':'}

os.makedirs(SAVE_DIR, exist_ok=True)


def load_gt(date):
    path = os.path.join(LAN_DIR, f'LAN_{date}.npy')
    img = np.load(path).astype(np.float32) 
    return img  # (C, H, W)


def load_fused(date, shift):
    path = os.path.join(FUSED_DIR, f'swin_CIA_{date}_shift{shift}px.tif')
    with rasterio.open(path) as src:
        img = src.read().astype(np.float32) / 10000.
    return img  # (C, H, W)


def compute_signature(image, mask, class_val):
    """Mean reflectance per band for pixels belonging to class_val."""
    sig = []
    for b in range(image.shape[0]):
        band = image[b]
        pixels = band[mask == class_val]
        pixels = pixels[(pixels > 0) & (pixels < 1)]  # exclude invalid
        sig.append(np.mean(pixels) if len(pixels) > 0 else np.nan)
    return np.array(sig)


def plot_signatures(date, mask):
    gt = load_gt(date)

    fused = {'GT': gt}
    for shift in SHIFTS:
        tag = f'shift{shift}px'
        try:
            fused[tag] = load_fused(date, shift)
        except FileNotFoundError:
            print(f'Missing: {tag} for {date}')

    x = np.arange(len(BAND_NAMES))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=False)
    fig.suptitle(f'Spectral signatures — CIA {date}', fontsize=13)

    for ax, (class_val, class_name) in zip(axes, CLASSES.items()):
        for tag, img in fused.items():
            sig = compute_signature(img, mask, class_val)
            ax.plot(x, sig,
                    label=tag,
                    color=COLORS.get(tag, 'gray'),
                    linestyle=LINESTYLE.get(tag, '-'),
                    linewidth=2,
                    marker='o',
                    markersize=5)

        ax.set_title(class_name, fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(BAND_NAMES, fontsize=9)
        ax.set_ylabel('Mean reflectance', fontsize=10)
        ax.set_xlabel('Band', fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(SAVE_DIR, f'spectral_sig_{date}.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {save_path}')


def main():
    # load mask
    mask = np.fromfile(MASK_PATH, dtype=np.uint8).reshape(2040, 1720)
    print(f'Mask loaded — irrigated pixels: {np.sum(mask==1)}, non-irrigated: {np.sum(mask==0)}')

    for date in DATES:
        plot_signatures(date, mask)


if __name__ == '__main__':
    main()