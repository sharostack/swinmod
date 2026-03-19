import os
import random
import argparse
import numpy as np
from tqdm import tqdm

import torch

# i/p mod_t,mod_r,landsat_r
# o/p landsat_t
def main():
    # reproducability and same patch gen
    random.seed(2021)
    np.random.seed(2021)
    torch.manual_seed(2021)
    torch.cuda.manual_seed_all(2021)
    torch.backends.cudnn.deterministic = True

    parser = argparse.ArgumentParser(description='Train Super Resolution Models')
    #height and width for each img
    parser.add_argument('--image_size', default=[2040, 1720], type=int, help='the image size (height, width)')
    parser.add_argument('--patch_size', default=256, type=int, help='training images crop size')
    parser.add_argument('--root_dir', default='/Users/sharo2/Downloads/cia/CIA_npy', help='Datasets root directory')

    opt = parser.parse_args()
    IMAGE_SIZE = opt.image_size
    PATCH_SIZE = opt.patch_size

    train_dates = ['2001_281_08oct', '2001_290_17oct', '2001_306_02nov',
               '2001_313_09nov', '2001_329_25nov', '2001_338_04dec',
               '2002_005_05jan', '2002_012_12jan', '2002_044_13feb',
               '2002_053_22feb', '2002_069_10mar', '2002_076_17mar',
               '2002_092_02apr', '2002_101_11apr']

# Test dates (do NOT include above):
# 2002_108_18apr, 2002_117_27apr, 2002_124_04may

    # split the whole image into several patches
    #each patch is 256x256 - 50% overlap
    PATCH_STRIDE = PATCH_SIZE // 2
    end_h = (IMAGE_SIZE[0] - PATCH_STRIDE) // PATCH_STRIDE * PATCH_STRIDE
    end_w = (IMAGE_SIZE[1] - PATCH_STRIDE) // PATCH_STRIDE * PATCH_STRIDE
    h_index_list = [i for i in range(0, end_h, PATCH_STRIDE)]
    w_index_list = [i for i in range(0, end_w, PATCH_STRIDE)]

    if (IMAGE_SIZE[0] - PATCH_STRIDE) % PATCH_STRIDE != 0:
        h_index_list.append(IMAGE_SIZE[0] - PATCH_SIZE)
    if (IMAGE_SIZE[1] - PATCH_STRIDE) % PATCH_STRIDE != 0:
        w_index_list.append(IMAGE_SIZE[1] - PATCH_SIZE)

    total_index = 0
    # path where the training patches saved in
    output_dir = '/Users/sharo2/Downloads/cia/CIA_Train'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # save all the train images into one numpy array
    total_original_images = np.zeros((len(train_dates), 2, 6, IMAGE_SIZE[0], IMAGE_SIZE[1]))
    for k in tqdm(range(len(train_dates))):
        cur_date = train_dates[k]
        mod_path = os.path.join(opt.root_dir, 'MODIS',   f'MOD_{cur_date}.npy')
        lan_path = os.path.join(opt.root_dir, 'Landsat', f'LAN_{cur_date}.npy')
        total_original_images[k, 0] = np.load(mod_path)
        total_original_images[k, 1] = np.load(lan_path)

    for k in tqdm(range(len(train_dates))):
        for i in range(len(h_index_list)):
            for j in range(len(w_index_list)):
                h_start = h_index_list[i]
                w_start = w_index_list[j]
        #simulates spatiotemporal fusion - current date is target date
        #random date is ref date
                ref_index = k
                while ref_index == k:
                    ref_index = np.random.choice(len(train_dates))
#make 1 training sample 
                images = []
                images.append(total_original_images[k, 0])
                images.append(total_original_images[k, 1])
                images.append(total_original_images[ref_index, 0])
                images.append(total_original_images[ref_index, 1])

                input_images = []
                for im in images:
                    #crop patch 6x256x256
                    input_images.append(im[:, h_start: h_start + PATCH_SIZE, w_start: w_start + PATCH_SIZE])
                    #shape 24x256x256
                input_images = np.concatenate(input_images, axis=0)
                # save the patch for training
                np.save(os.path.join(output_dir, str(total_index) + '.npy'), input_images)

                total_index += 1

    assert total_index == len(train_dates) * len(h_index_list) * len(w_index_list)


if __name__ == '__main__':
    main()