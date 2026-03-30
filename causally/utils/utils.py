import datetime
import importlib
import random
import torch.nn as nn
import numpy as np
import configparser
import os
import torch
from causally.data.dataloader import Dataset, TorchDataLoader
from causally.utils.arguments import Torch_models

def get_function(model_name):
    raise NotImplementedError('Not support models!!!')

# Create dataset
def create_dataset(config):
    return Dataset(config)

def initial_weight(source_layers, target_layers):
    linear_layer_indices = []
    linear_layer_output_sizes = []
    for i, layer in enumerate(source_layers):
        if isinstance(layer, nn.Linear):
            linear_layer_indices.append(i)
            linear_layer_output_sizes.append(layer.out_features)
    for i in linear_layer_indices:
        source_layer = source_layers[i]
        target_layer = target_layers[i]

        source_weight = source_layer.state_dict()['weight']
        source_bias = source_layer.state_dict()['bias']

        target_weight = target_layer.state_dict()['weight']
        target_bias = target_layer.state_dict()['bias']

        target_weight[:, :] = 0
        target_bias[:] = 0

        target_weight[:source_weight.shape[0], :source_weight.shape[1]] = source_weight
        target_bias[:source_bias.shape[0]] = source_bias
        target_layer.load_state_dict({'weight': target_weight, 'bias': target_bias})
        target_layer.weight[:source_weight.shape[0], :source_weight.shape[1]].detach()
        target_layer.bias[:source_bias.shape[0]].detach()
def data_preparation(config,dataset):
    train_data = TorchDataLoader(config=config,dataset=dataset.train,batch_size=config['train_batch_size'],shuffle=True)

    if config['robustness']: config['testing'] = True
    valid_data_1 = TorchDataLoader(config=config,dataset=dataset.val1,batch_size=config['eval_batch_size'],shuffle=False)
    valid_data = TorchDataLoader(config=config,dataset=dataset.val,batch_size=config['eval_batch_size'],shuffle=False)
    test_treated_data = TorchDataLoader(config=config,dataset=dataset.test_treated,
                                 batch_size=config['eval_batch_size'],shuffle=False)
    test_control_data = TorchDataLoader(config=config, dataset=dataset.test_control,
                                        batch_size=config['eval_batch_size'], shuffle=False)

    train_treated_data = TorchDataLoader(config=config,dataset=dataset.train_treated,
                                 batch_size=config['train_batch_size'],shuffle=False)
    train_control_data = TorchDataLoader(config=config, dataset=dataset.train_control,
                                        batch_size=config['train_batch_size'], shuffle=False)                                            

    test_data = TorchDataLoader(config=config, dataset=dataset.test,
                                        batch_size=config['eval_batch_size'], shuffle=False)           
    if config['testing']: config['testing'] = False

    return train_data, valid_data, valid_data_1, test_treated_data, test_control_data, train_treated_data, train_control_data, test_data


def getRootPath():
    curPath = os.path.abspath(os.path.dirname(__file__))
    rootPath = curPath[:curPath.find('UITE')+len('UITE')]

    return rootPath

def get_local_time():
    r"""Get current time

    Returns:
        str: current time
    """
    cur = datetime.datetime.now()
    cur = cur.strftime('%b-%d-%Y_%H-%M-%S')

    return cur


def ensure_dir(dir_path):
    r"""Make sure the directory exists, if it does not exist, create it

    Args:
        dir_path (str): directory path

    """
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)
def zero_model(reference_layers):

    zero_model_layers = nn.Sequential(*[
        copy_layer_with_zeros(layer) for layer in reference_layers
    ])
    return zero_model_layers

def copy_layer_with_zeros(layer):
    if isinstance(layer, nn.Linear):
        copied_layer = nn.Linear(layer.in_features, layer.out_features)
        nn.init.zeros_(copied_layer.weight)
        nn.init.zeros_(copied_layer.bias)
        return copied_layer
    elif isinstance(layer, nn.ReLU):
        return nn.ReLU()
    elif isinstance(layer, nn.BatchNorm1d):
        copied_layer = nn.BatchNorm1d(layer.num_features)
        nn.init.zeros_(copied_layer.weight)
        nn.init.zeros_(copied_layer.bias)
        nn.init.zeros_(copied_layer.running_mean)
        nn.init.zeros_(copied_layer.running_var)
        return copied_layer
    else:
        raise ValueError(f"Unsupported layer type: {type(layer)}")
def compute_weight_bias_l2_norm(source_layers, target_layers):
    linear_layer_indices = []
    linear_layer_output_sizes = []
    for i, layer in enumerate(source_layers):
        if isinstance(layer, nn.Linear):
            linear_layer_indices.append(i)
            linear_layer_output_sizes.append(layer.out_features)

    total_l2_norm = 0.0

    for i in linear_layer_indices:
        source_layer = source_layers[i]
        target_layer = target_layers[i]

        source_weight = source_layer.state_dict()['weight']
        source_bias = source_layer.state_dict()['bias']

        target_weight = target_layer.state_dict()['weight']
        target_bias = target_layer.state_dict()['bias']

        # Calculate weight and bias difference
        weight_diff = target_weight[:source_weight.shape[0], :source_weight.shape[1]] - source_weight
        bias_diff = target_bias[:source_bias.shape[0]] - source_bias

        # Calculate L2 norm
        weight_l2_norm = torch.norm(weight_diff, p=2)
        bias_l2_norm = torch.norm(bias_diff, p=2)
        total_l2_norm += weight_l2_norm + bias_l2_norm

    return total_l2_norm



def get_model(model_name):
    from causally.model.TSPF import TSPF
    return TSPF

def get_trainer(model):
    from causally.trainer.Torchtrainer import TorchTrainer
    return TorchTrainer

def early_stopping(value, best, cur_step, max_step, bigger=True):
    r""" validation-based early stopping

    Args:
        value (float): current result
        best (float): best result
        cur_step (int): the number of consecutive steps that did not exceed the best result
        max_step (int): threshold steps for stopping
        bigger (bool, optional): whether the bigger the better

    Returns:
        tuple:
        - float,
          best result after this step
        - int,
          the number of consecutive steps that did not exceed the best result after this step
        - bool,
          whether to stop
        - bool,
          whether to update
    """
    stop_flag = False
    update_flag = False
    if bigger:
        if value > best:
            cur_step = 0
            best = value
            update_flag = True
        else:
            cur_step += 1
            if cur_step > max_step:
                stop_flag = True
    else:
        if value < best:
            cur_step = 0
            best = value
            update_flag = True
        else:
            cur_step += 1
            if cur_step > max_step:
                stop_flag = True
    return best, cur_step, stop_flag, update_flag


def calculate_valid_score(valid_result, valid_metric=None):

    if valid_metric:
        return valid_result[valid_metric]
    else:
        return valid_result['Recall@10']


def dict2str(result_dict):

    result_str = ''
    for metric, value in result_dict.items():
        result_str += str(metric) + ' : ' + '%.04f' % value + '    '
    return result_str


def init_seed(seed, reproducibility):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if reproducibility:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    else:
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
