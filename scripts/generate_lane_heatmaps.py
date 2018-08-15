import json
import h5py
import numpy as np
from PIL import Image
from pathlib import Path
from tqdm import tqdm
from scipy import signal
from matplotlib import pyplot as plt
from matplotlib import patches as mPatches
from matplotlib.path import Path as mPath
from multiprocessing import Pool

lane_classes = [
    "lane/crosswalk",
    "lane/road curb",
    # "lane/double other", --> ignore
    "lane/double white", # --> replaced
    "lane/double yellow",
    # "lane/single other", --> ignore
    "lane/single white",
    "lane/single yellow"
]

replace_map = {
    ("lane/double white", "solid") : ("lane/double yellow", "solid"),
    ("lane/double white", "dashed") : ("lane/single white", "dashed")
}

class_map = {
    ("lane/crosswalk") : 0,
    ("lane/road curb") : 1,
    ("lane/single white", "solid") : 2,
    ("lane/single white", "dashed") : 3,
    ("lane/double white", "solid") : 4,
    ("lane/double white", "dashed") : 5,
    ("lane/single yellow", "solid") : 6,
    ("lane/single yellow", "dashed") : 7,
    ("lane/double yellow", "solid") : 8,
    ("lane/double yellow", "dashed") : 9,
}

NUM_CLASSES = len(class_map.keys())

def get_gaussian_kernel(ks):
    t = np.linspace(-10, 10, 30)
    b = np.exp(-ks *(t**2))
    b = b / np.trapz(b)
    k = b[:, np.newaxis] * b[np.newaxis, :]
    return k

mask_kernel = get_gaussian_kernel(0.005)

def poly2patch(poly2d, closed=False, alpha=1., color=None):
    moves = {'L': mPath.LINETO, 'C': mPath.CURVE4}
    points = [p[:2] for p in poly2d]
    codes = [moves[p[2]] for p in poly2d]
    codes[0] = mPath.MOVETO

    if closed:
        points.append(points[0])
        codes.append(Path.CLOSEPOLY)

    if color is None:
        color = [1, 0, 0]

    return mPatches.PathPatch(
        mPath(points, codes),
        facecolor=color if closed else 'none',
        edgecolor=color,  # if not closed else 'none',
        lw=1, alpha=alpha,
        antialiased=False, snap=True)

def poly2d_distance(p1, p2):
    if ((p1['category'] == "lane/road curb") or
        (p2['category'] == "lane/road curb") or
        (p1['category'] != p2['category']) or
        (p1['attributes']['style'] != p2['attributes']['style'])):
        return np.inf
    p1 = p1['poly2d']
    p2 = p2['poly2d']
    if len(p1) != len(p2): return np.inf
    p1 = sorted(p1)
    p2 = sorted(p2)
    dist = 0
    for (x1, y1, _), (x2, y2, _) in zip(p1, p2):
        dist += ((y2-y1)**2 + (x2-x1)**2)**0.5
    dist /= len(p1)
    return dist

def generate_label(arg):
    label, image_path, outdir, kernel = arg

    label = label.as_posix()
    label = json.load(open(label))
    img   = (image_path / (label['name']+'.jpg')).as_posix()
    img   = Image.open(img).convert('RGB')

    w, h  = img.size

    lanes = []
    for obj in label['frames'][0]['objects']:
        if obj['category'] in lane_classes: lanes.append(obj)

    for i in range(len(lanes) - 1):
        l1 = lanes[i]
        l2 = lanes[i + 1]
        if poly2d_distance(l1, l2) < 100:
            l2['id'] = l1['id']

    combined_lanes = {}
    for lane in lanes:
        if lane['id'] not in combined_lanes:
            cat, style = lane['category'], lane['attributes']['style']
            if (cat, style) in replace_map:
                cat, style = replace_map[(cat, style)]
            combined_lanes[lane['id']] = ((cat, style), [])
        combined_lanes[lane['id']][1].append(lane['poly2d'])

    target_img = np.zeros((NUM_CLASSES, h, w), dtype=np.float)
    instances = [[] for _ in range(NUM_CLASSES)]

    dpi = 512
    for _id in combined_lanes:
        (cat, style), poly = combined_lanes[_id]
        if (cat, style) in class_map:
            class_id = class_map[(cat, style)]
        else :
            class_id = class_map[(cat)]
        fig = plt.figure(figsize=(w/dpi, h/dpi), dpi=dpi)
        ax  = fig.add_axes([0.0, 0.0, 1.0, 1.0], frameon=False)
        ax.set_xlim(0, w - 1)
        ax.set_ylim(0, h - 1)
        ax.invert_yaxis()
        for p in poly: ax.add_patch(poly2patch(p))
        fig.canvas.draw()
        X = np.array(fig.canvas.renderer._renderer)
        plt.close(fig)

        X = np.array(X[:, :, :3] != np.array([255, 255, 255]), dtype=np.float).sum(2)
        x, y = np.where(X > 0)

        X = signal.fftconvolve(X, kernel, mode='same')
        target_img[class_id][X > target_img[class_id]] = X[X > target_img[class_id]]
        instances[class_id].append(np.vstack((x, y)).swapaxes(0, 1))

    hf = h5py.File((outdir / (label['name']+'.h5')).as_posix(), 'w')
    hf.create_dataset('heatmap', data=target_img, compression='gzip')
    for i in range(NUM_CLASSES):
        gr = hf.create_group('instances/'+str(i))
        for j, inst in enumerate(instances[i]):
            gr.create_dataset(str(j), data=inst, compression='gzip')
    hf.close()

def main(args):

    image_path = Path(args.data_root) / 'images' / '100k' / args.data_type
    label_path = Path(args.data_root) / 'labels' / '100k' / args.data_type

    labels = sorted(list(label_path.glob('*.json')))

    kernel = get_gaussian_kernel(args.kernel_size)
    outdir = Path(args.outdir)

    pool = Pool(args.num_proc)
    task_args = [(l, image_path, outdir, kernel) for l in labels]
    # task_args = task_args[: 2]
    for _ in tqdm(pool.imap_unordered(generate_label, task_args), total=len(task_args)):
        pass # just for tqdm print
    pool.close()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=str, required=True)
    parser.add_argument('--data-type', type=str, default='train')
    parser.add_argument('--outdir', type=str, default='./')
    parser.add_argument('--num-proc', type=int, default=4)
    parser.add_argument('--kernel-size', type=float, default=0.05)
    args = parser.parse_args()
    main(args)
