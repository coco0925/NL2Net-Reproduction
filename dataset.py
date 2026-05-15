import torch
import numpy as np
import scipy.io as sio


def _extract_3d_from_value(value):
    arr = np.asarray(value)

    if arr.ndim == 3 and np.issubdtype(arr.dtype, np.number):
        return arr

    # MATLAB struct array case (e.g., hsi with field Data)
    if isinstance(value, np.ndarray) and value.dtype.names is not None:
        preferred = ['Data', 'data', 'cube', 'img', 'image', 'HSI', 'hsi']
        for name in preferred:
            if name in value.dtype.names:
                nested = np.asarray(value[name])
                for item in nested.flat:
                    out = _extract_3d_from_value(item)
                    if out is not None:
                        return out

    # object array case
    if isinstance(value, np.ndarray) and value.dtype == object:
        for item in value.flat:
            out = _extract_3d_from_value(item)
            if out is not None:
                return out

    return None


def _get_image_from_mat(input_data):
    # Prefer common key names, then fall back to the first 3D numeric array.
    for key in ['data', 'img', 'image', 'hsi', 'HSI']:
        if key in input_data and isinstance(input_data[key], np.ndarray):
            out = _extract_3d_from_value(input_data[key])
            if out is not None:
                return out

    for key, value in input_data.items():
        if key.startswith('__'):
            continue
        out = _extract_3d_from_value(value)
        if out is not None:
            return out

    raise KeyError('No 3D hyperspectral image array found in .mat file.')

def NL2NetData(opt):
    
    # train dataloader
    data_dir = './data/'
    image_file = data_dir + opt.dataset + '.mat'
    
    input_data = sio.loadmat(image_file)
    image = _get_image_from_mat(input_data)
    image = image.astype(np.float32)

    image = ((image - image.min()) / (image.max() - image.min()))
    band = image.shape[2]

    train_data = np.expand_dims(image, axis=0)
    loader_train = torch.from_numpy(train_data.transpose(0,3,1,2)).type(torch.FloatTensor)
        
    print("The training dataloader construction process is done")
    print('-' * 50)
    return loader_train, band