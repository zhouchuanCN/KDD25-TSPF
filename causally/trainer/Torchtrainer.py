import os
import torch
import torch.optim as optim
from torch.nn.utils.clip_grad import clip_grad_norm_
import numpy as np
import matplotlib.pyplot as plt

from time import time
from logging import getLogger
import torch.nn as nn
from causally.utils.utils import ensure_dir, get_local_time, early_stopping
from causally.trainer.AbstractTrainer import AbstractTrainer
class TorchTrainer(AbstractTrainer):

    def __init__(self, config, model):
        super(TorchTrainer, self).__init__(config, model)

        self.logger = getLogger()
        self.learner = config['optimizer']
        self.learning_rate1 = config['learning_rate1']
        self.learning_rate2 = config['learning_rate2']
        self.epochs1 = config['epochs1']
        self.epochs2 = config['epochs2']

        self.eval_step = config['eval_step']
        self.stopping_step = config['stopping_step']
        self.clip_grad_norm = config['clip_grad_norm']
        self.valid_metric_bigger = config['valid_metric_bigger']
        self.test_batch_size = config['eval_batch_size']
        self.device = config['device']
        self.checkpoint_dir = config['checkpoint_dir']
        ensure_dir(self.checkpoint_dir)
        saved_model_file = '{}-{}-{}.pth'.format(self.config['model'],self.config['dataset'], get_local_time())
        self.saved_model_file = os.path.join(self.checkpoint_dir, saved_model_file)
        self.start_epoch = 0
        self.cur_step = 0
        self.best_valid_score = -1000000
        self.best_valid_result = None
        self.train_loss_dict = dict()
        self.optimizer = None

    def to_device(self,x,t,y,w,T_new):
        return x.to(self.device),t.to(self.device),y.to(self.device),w.to(self.device),T_new.to(self.device)

    @torch.no_grad()
    def _valid_epoch(self, val_data):
        self.model.eval()
        total_loss = 0.0
        
        if self.model.process == 1:
            n_samples = val_data.dataset['T_new'].isna().sum()
        else:
            n_samples = val_data.dataset['T_new'].notna().sum()
            
        if n_samples == 0:
            return 0.0

        for x,t,y,w,T_new in val_data:
            x,t,y,w,T_new = self.to_device(x,t,y,w,T_new)
            
            mask_rct = (T_new != -1).squeeze(1)
            mask_obs = (T_new == -1).squeeze(1)

            x_rct, t_rct, y_rct = x[mask_rct], t[mask_rct], y[mask_rct]
            x_obs, t_obs, y_obs = x[mask_obs], t[mask_obs], y[mask_obs]

            if self.model.process == 1:
                if x_obs.size(0) > 0:
                    losses = self.model.calculate_loss(x_obs, t_obs, y_obs, w)
                    total_loss += losses.item()
            else:
                if x_rct.size(0) > 0:
                    losses = self.model.calculate_loss(x_rct, t_rct, y_rct, w)
                    total_loss += losses.item()

        return total_loss / n_samples   

    def _train_epoch(self, train_data, loss_func=None):
        if self.model.process == 1:
            self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate1)
            n_samples = train_data.dataset['T_new'].isna().sum()
        else:
            self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate2)
            n_samples = train_data.dataset['T_new'].notna().sum()
        self.model.train()
        loss_func = loss_func or self.model.calculate_loss
        total_loss = 0.0
        for x, t, y, w, T_new in train_data:
            x, t, y, w, T_new = self.to_device(x, t, y, w, T_new)
            mask_rct = (T_new != -1).squeeze(1)
            mask_obs = (T_new == -1).squeeze(1)

            x_rct, t_rct, y_rct = x[mask_rct], t[mask_rct], y[mask_rct]
            x_obs, t_obs, y_obs = x[mask_obs], t[mask_obs], y[mask_obs]

            if self.model.process == 1:
                if x_obs.size(0) <= 1:
                    continue
            else:
                if x_rct.size(0) <= 1:
                    continue

            self.optimizer.zero_grad()

            if self.model.process == 1:
                losses = loss_func(x_obs, t_obs, y_obs, w)

            else:
                losses = loss_func(x_rct, t_rct, y_rct, w)

            total_loss += losses.item()
            losses.backward()
            if self.clip_grad_norm:
                clip_grad_norm_(self.model.parameters(), self.clip_grad_norm)
            self.optimizer.step()

        return total_loss / n_samples


    def _save_checkpoint(self, epoch):

        state = {
            'config': self.config,
            'epoch': epoch,
            'cur_step': self.cur_step,
            'best_valid_score': self.best_valid_score,
            'state_dict': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'model': self.model
        }
        torch.save(state, self.saved_model_file)

    def resume_checkpoint(self, resume_file):

        resume_file = str(resume_file)
        checkpoint = torch.load(resume_file)
        self.start_epoch = checkpoint['epoch'] + 1
        self.cur_step = checkpoint['cur_step']
        self.best_valid_score = checkpoint['best_valid_score']

        # load architecture params from checkpoint
        if checkpoint['config']['model'].lower() != self.config['model'].lower():
            self.logger.warning('Architecture configuration given in config file is different from that of checkpoint. '
                                'This may yield an exception while state_dict is being loaded.')
        self.model.load_state_dict(checkpoint['state_dict'])

        # load optimizer state from checkpoint only when optimizer type is not changed
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        message_output = 'Checkpoint loaded. Resume training from epoch {}'.format(self.start_epoch)
        self.logger.info(message_output)

    def _check_nan(self, loss):
        if torch.isnan(loss):
            raise ValueError('Training loss is nan')

    def _generate_train_loss_output(self, epoch_idx, s_time, e_time, losses):
        train_loss_output = 'epoch %d training [time: %.2fs, ' % (epoch_idx, e_time - s_time)
        if isinstance(losses, tuple):
            train_loss_output = ', '.join('train_loss%d: %.4f' % (idx + 1, loss) for idx, loss in enumerate(losses))
        else:
            train_loss_output += 'train loss: %.4f' % losses
        return train_loss_output + ']'

    def fit(self, train_data, valid_data=None, verbose=True, saved=True):
        if self.model.process == 1:
            self.epochs = self.epochs1
        else:
            self.epochs = self.epochs2

        if saved and self.start_epoch >= self.epochs:
            self._save_checkpoint(-1)

        for epoch_idx in range(self.start_epoch, self.epochs):
            training_start_time = time()
            train_loss = self._train_epoch(train_data)
            self.train_loss_dict[epoch_idx] = sum(train_loss) if isinstance(train_loss, tuple) else train_loss
            training_end_time = time()
            train_loss_output = \
                self._generate_train_loss_output(epoch_idx, training_start_time, training_end_time, train_loss)
            if verbose:
                self.logger.info(train_loss_output)

            # eval
            if self.eval_step <= 0 or not valid_data:
                if saved:
                    self._save_checkpoint(epoch_idx)
                    update_output = 'Saving current best: process_%s' % self.saved_model_file
                    if verbose:
                        self.logger.info(update_output)
                continue
                if (epoch_idx + 1) % self.eval_step == 0:
                    valid_start_time = time()
                    valid_loss = self._valid_epoch(valid_data)
                    # We want to minimize valid_loss, so valid_score is -valid_loss if bigger=True
                    valid_score = -valid_loss
                    self.best_valid_score, self.cur_step, stop_flag, update_flag = early_stopping(
                        valid_score, self.best_valid_score, self.cur_step,
                        max_step=self.stopping_step, bigger=self.valid_metric_bigger)
                    valid_end_time = time()
                    valid_score_output = "epoch %d evaluating [time: %.2fs, validation_loss: %f]" % \
                                         (epoch_idx, valid_end_time - valid_start_time, valid_loss)
                    if verbose:
                        self.logger.info(valid_score_output)
                    if update_flag:
                        if saved:
                            self._save_checkpoint(epoch_idx)
                            update_output = 'Saving current best: process_%s' % self.saved_model_file
                            if verbose:
                                self.logger.info(update_output)

                    if stop_flag:
                        stop_output = 'Finished training, best eval result in epoch %d' % \
                                      (epoch_idx - self.cur_step * self.eval_step)
                        if verbose:
                            self.logger.info(stop_output)
                        break
            return -self.best_valid_score

    def criterion(self, x, y):

        return np.mean(np.square(x - y))
    @torch.no_grad()
    def evaluate(self, test_treated_data, test_control_data, train_treated_data, train_control_data, load_best_model=True, model_file=None):
        if load_best_model and os.path.exists(model_file if model_file else self.saved_model_file):
            checkpoint_file = model_file if model_file else self.saved_model_file
            checkpoint = torch.load(checkpoint_file)
            self.model.load_state_dict(checkpoint['state_dict'], False)
            message_output = 'Loading model structure and parameters from {}'.format(checkpoint_file)
            self.logger.info(message_output)
        self.model.eval()

        n_samples_test = test_treated_data.get_X_size()[0]
        n_samples_train = train_treated_data.get_X_size()[0]

        criterion = nn.MSELoss(reduction='sum')

        pehe2_out = []
        for xy1, xy0 in zip(test_treated_data, test_control_data):
            if self.model.process == 1:
                temp_a = nn.MSELoss(reduction='none')(
                    self.model(xy1[0].to(self.device), xy1[1].to(self.device))[2].squeeze() -
                    self.model(xy0[0].to(self.device), xy0[1].to(self.device))[2].squeeze(),
                    xy1[2].squeeze().to(self.device) - xy0[2].squeeze().to(self.device))
            else:
                temp_a = nn.MSELoss(reduction='none')(
                    self.model(xy1[0].to(self.device), xy1[1].to(self.device))[3].squeeze() -
                    self.model(xy0[0].to(self.device), xy0[1].to(self.device))[3].squeeze(),
                    xy1[2].squeeze().to(self.device) - xy0[2].squeeze().to(self.device))
            pehe2_out.extend(temp_a)
        pehe2_out = sum(pehe2_out)/ n_samples_test
        pehe2_in = []
        for xy1, xy0 in zip(train_treated_data, train_control_data):
            if self.model.process == 1:
                temp_a = nn.MSELoss(reduction='none')(
                    self.model(xy1[0].to(self.device), xy1[1].to(self.device))[2].squeeze() -
                    self.model(xy0[0].to(self.device), xy0[1].to(self.device))[2].squeeze(),
                    xy1[2].squeeze().to(self.device) - xy0[2].squeeze().to(self.device))
            else:
                temp_a = nn.MSELoss(reduction='none')(
                     self.model(xy1[0].to(self.device), xy1[1].to(self.device))[3].squeeze() -
                     self.model(xy0[0].to(self.device), xy0[1].to(self.device))[3].squeeze(),
                     xy1[2].squeeze().to(self.device) - xy0[2].squeeze().to(self.device))
            pehe2_in.extend(temp_a)
        pehe2_in = sum(pehe2_in)/ n_samples_train
        if self.model.process == 1:
            pred_mean_ate_out = sum(sum(
                  -self.model(xy0[0].to(self.device), xy0[1].to(self.device))[2] + self.model(xy1[0].to(self.device),
                                                                                           xy1[1].to(self.device))[2]) for
                                      xy1, xy0 in zip(test_treated_data, test_control_data)) / n_samples_test
            pred_mean_ate_in = sum(sum(
                  -self.model(xy0[0].to(self.device), xy0[1].to(self.device))[2] + self.model(xy1[0].to(self.device),
                                                                                           xy1[1].to(self.device))[2]) for
                                     xy1, xy0 in zip(train_treated_data, train_control_data)) / n_samples_train
        else:


            pred_mean_ate_out = sum(sum(
                  -self.model(xy0[0].to(self.device), xy0[1].to(self.device))[3] + self.model(xy1[0].to(self.device),
                          xy1[1].to(self.device))[3]) for xy1, xy0 in zip(test_treated_data, test_control_data)) / n_samples_test

            pred_mean_ate_in = sum(sum(
                  -self.model(xy0[0].to(self.device), xy0[1].to(self.device))[3] + self.model(xy1[0].to(self.device),
                          xy1[1].to(self.device))[3]) for xy1, xy0 in zip(train_treated_data, train_control_data)) / n_samples_train

        true_mean_ate_test = sum(sum(xy1[2].to(self.device) - xy0[2].to(self.device)) for xy1,
                      xy0 in zip(test_treated_data, test_control_data)) / n_samples_test

        true_mean_ate_train = sum(sum(xy1[2].to(self.device) - xy0[2].to(self.device)) for xy1,
                      xy0 in zip(train_treated_data, train_control_data)) / n_samples_train

        ate_in = torch.abs(pred_mean_ate_in-true_mean_ate_train).item()
        ate_out = torch.abs(pred_mean_ate_out-true_mean_ate_test).item()
        pehe_in = np.sqrt(pehe2_in.item())
        pehe_out = np.sqrt(pehe2_out.item())

        return {'pehe_in': pehe_in, 'pehe_out': pehe_out, 'ate_in': ate_in, 'ate_out': ate_out}

    def plot_train_loss(self, show=True, save_path=None):

        epochs = list(self.train_loss_dict.keys())
        epochs.sort()
        values = [float(self.train_loss_dict[epoch]) for epoch in epochs]
        plt.plot(epochs, values)
        plt.xticks(epochs)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        if show:
            plt.show()
        if save_path:
            plt.savefig(save_path)