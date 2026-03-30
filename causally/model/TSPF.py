import torch
import torch.nn as nn
from causally.model.utils import get_linear_layers
from causally.model.abstract_model import AbstractModel
from causally.model.utils import cal_wass
import torch.nn.functional as F
import pandas as pd
import numpy as np
from causally.model.utils import MMDDistance
from causally.utils.utils import compute_weight_bias_l2_norm, zero_model, copy_layer_with_zeros

class TSPF(nn.Module):
    def __init__(self, config, dataset):
        super(TSPF, self).__init__()
        self.config = config
        self.dataset = dataset
        self.alpha = config['alpha']
        self.process = None
        self.rct_ratio = config['rct_ratio']
        self.beta = config['beta']
        self.gamma1 = config['gamma1']
        self.bn = self.config['bn']
        self.lambda_reg1 = config['lambda_reg1']
        self.lambda_repre = config['lambda_repre']
        self.lambda_rct = config['lambda_rct']
        self.in_feature = dataset.size[1]
        self.repre_obs_layer_size = config['repre_obs_layer_sizes']
        self.repre_rct_layer_size = config['repre_rct_layer_sizes']
        self.pre_tre_rct_layer_size = config['pre_tre_rct_layer_size']
        self.pre_con_rct_layer_size = config['pre_con_rct_layer_size']
        self.pre_tre_obs_layer_size = config['pre_tre_obs_layer_size']
        self.pre_con_obs_layer_size = config['pre_con_obs_layer_size']

        # Define representation layers for OBS and RCT
        self.repre_rct_layers = nn.Sequential(*(([nn.BatchNorm1d(self.in_feature)] if self.bn else [])
                                            + get_linear_layers(self.in_feature, self.repre_rct_layer_size, self.bn,
                                                                nn.ReLU)))

        self.repre_obs_layers = nn.Sequential(*(([nn.BatchNorm1d(self.in_feature)] if self.bn else [])
                                            + get_linear_layers(self.in_feature, self.repre_obs_layer_size, self.bn,
                                                                nn.ReLU)))


        self.pred_control_obs_layers = nn.Sequential(
            *get_linear_layers(self.repre_obs_layer_size[-1],
                               self.pre_con_obs_layer_size, False, nn.ReLU))
        self.pred_control_obs_layers.add_module('out_obs0', nn.Linear(self.pre_con_obs_layer_size[-1], 1))
        self.pred_treatment_obs_layers = nn.Sequential(
            *get_linear_layers(self.repre_obs_layer_size[-1],
                               self.pre_tre_obs_layer_size, False, nn.ReLU))
        self.pred_treatment_obs_layers.add_module('out_obs1', nn.Linear(self.pre_tre_obs_layer_size[-1], 1))

        self.decoder_layers = nn.Sequential(*get_linear_layers(list(reversed(self.repre_obs_layer_size))[0], list(reversed(self.repre_obs_layer_size)) + [self.in_feature], self.bn, nn.ReLU))

        # Define pred layers
        self.pred_layers_control = nn.Sequential(
            *get_linear_layers(self.repre_rct_layer_size[-1] + self.repre_obs_layer_size[-1],
                              self.pre_con_rct_layer_size, False, nn.ReLU))
        self.pred_layers_control.add_module('out_rct0', nn.Linear(self.pre_con_rct_layer_size[-1], 1))
        self.pred_layers_treat = nn.Sequential(
            *get_linear_layers(self.repre_rct_layer_size[-1] + self.repre_obs_layer_size[-1],
                               self.pre_tre_rct_layer_size, False, nn.ReLU))
        self.pred_layers_treat.add_module('out_rct1', nn.Linear(self.pre_tre_rct_layer_size[-1], 1))
        self.mse_loss = nn.MSELoss(reduction='none')
        self.sigmoid = nn.Sigmoid()
        self.Club = CLUB(hidden_size=10)
        self.mmd_distance = MMDDistance()
        self.zero_model = zero_model(self.repre_rct_layers)


    def forward(self, x, t):
        if self.process == 1:
            z_obs = self.repre_obs_layers(x)
            recon_x = self.decoder_layers(z_obs)
            y_tilde = torch.where(t == 1, self.pred_treatment_obs_layers(z_obs), self.pred_control_obs_layers(z_obs))
            return (z_obs, recon_x, y_tilde)
        else:
            z_obs = self.repre_obs_layers(x).detach()
            
            z_rct = self.repre_rct_layers(x)
            combined_repre = torch.cat((z_rct, z_obs), dim=1)
            
            combined_pred = torch.where(t == 1, self.pred_layers_treat(combined_repre), self.pred_layers_control(combined_repre))
            return (z_obs, z_rct, combined_repre, combined_pred)

    def calculate_loss(self, x, t, y, w):
        if self.process == 1:
            (z_obs, recon_x, y_tilde) = self.forward(x,t)
            l_obs = torch.sum(self.mse_loss(y_tilde, y))
            l_rec = torch.sum(self.mse_loss(recon_x, x))
            imb_loss = self.mmd_distance(z_obs, t, w)
            total_loss = l_obs + self.gamma1 * l_rec
            return total_loss
        else:
            (z_obs, z_rct, combined_repre, combined_pred) = self.forward(x,t)
            L_f= torch.sum(self.mse_loss(combined_pred, y))
            L_mi = self.Club(z_obs, z_rct)
            L_repre = compute_weight_bias_l2_norm(self.pred_control_obs_layers, self.pred_layers_control)+ compute_weight_bias_l2_norm(self.pred_treatment_obs_layers, self.pred_layers_treat)
            L_rct = compute_weight_bias_l2_norm(self.zero_model, self.repre_rct_layers)
            total_loss = L_f
            return total_loss

    def predict(self, x, t):
        if self.process == 1:
            (_,_,y) = self.forward(x, t)
        else:
            (_, _, _, y) = self.forward(x, t)
        return y


class CLUB(nn.Module):
    def __init__(self, hidden_size):
        super(CLUB, self).__init__()
        self.hidden_size = hidden_size
        self.layers = None

    def get_mu_logvar(self, x_samples):
        mu = self.p_mu(x_samples)
        logvar = self.p_logvar(x_samples)
        return mu, logvar

    def forward(self, x_samples, y_samples):
        if self.layers is None:
            x_dim = x_samples.size(1)
            y_dim = y_samples.size(1)
            self.p_mu = nn.Sequential(
                nn.Linear(x_dim, self.hidden_size // 2),
                nn.ReLU(),
                nn.Linear(self.hidden_size // 2, y_dim)
            )
            self.p_logvar = nn.Sequential(
                nn.Linear(x_dim, self.hidden_size // 2),
                nn.ReLU(),
                nn.Linear(self.hidden_size // 2, y_dim),
                nn.Tanh()
            )
        mu, logvar = self.get_mu_logvar(x_samples)
        positive = -0.5 * ((mu - y_samples)**2) / logvar.exp()
        prediction_1 = mu.unsqueeze(1)
        y_samples_1 = y_samples.unsqueeze(0)
        negative = -0.5 * ((y_samples_1 - prediction_1)**2).mean(dim=1) / logvar.exp()
        loss = (positive.sum(dim=-1) - negative.sum(dim=-1)).mean()
        return loss

    def loglikeli(self, x_samples, y_samples):
        mu, logvar = self.get_mu_logvar(x_samples)
        return (-(mu - y_samples)**2 /logvar.exp()-logvar).sum(dim=1).mean(dim=0)

    def learning_loss(self, x_samples, y_samples):
        return -self.loglikeli(x_samples, y_samples).sum(dim=1).mean()
