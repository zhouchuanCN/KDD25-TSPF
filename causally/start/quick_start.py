import logging
from logging import getLogger
import torch
import numpy as np
from causally.utils.utils import get_model, get_trainer, init_seed, initial_weight
from causally.utils.logger import init_logger
from causally.utils.logger import set_color
from causally.utils.utils import create_dataset, data_preparation
import torch.nn as nn

def run_casual(config=None):
    # configurations initialization
    init_seed(config['seed'], config['reproducibility'])
    # logger initialization
    init_logger(config)

    logger = getLogger()
    dataset = create_dataset(config)
    results={'ate_in':[],'pehe_in':[],'ate_out':[],'pehe_out':[]}

    # dataset filtering
    treated_ratios = []
    control_ratios = []
    while config['start_order'] <= config['end_order']:
        logger.info(config)
        logger.info(dataset)
        logger.info('[{}-{}]'.format(config['model'], config['start_order']))

        # dataset splitting
        train_data, valid_data, valid_data_1, test_treated_data, test_control_data, train_treated_data, train_control_data, test_data = data_preparation(config, dataset)
        
        # model loading and initialization
        model = get_model(config['model'])(config, train_data).to(config['device'])
        logger.info(model)
        trainer = get_trainer(config['model'])(config, model)

        # Stage 1: Pretraining
        model.process = 1
        best_valid_score = trainer.fit(train_data, valid_data_1)
        test_result = trainer.evaluate(test_treated_data, test_control_data, train_treated_data, train_control_data)
        print('stage1 done!')
        
        # Initialize Stage 2 weights based on Stage 1
        if config['model'] == 'TSPF':
            initial_weight(model.pred_control_obs_layers, model.pred_layers_control)
            initial_weight(model.pred_treatment_obs_layers, model.pred_layers_treat)
            for param in model.repre_rct_layers.parameters():
                torch.nn.init.constant_(param, 0)
            print('initial done!')
        
        # Stage 2: Finetuning
        model.process = 2
        best_valid_score = trainer.fit(train_data, valid_data)
        test_result = trainer.evaluate(test_treated_data, test_control_data, train_treated_data, train_control_data)
        print('stage2 done!')
        
        logger.info(set_color('best valid ', 'yellow') + f': {best_valid_score}')
        logger.info(set_color('test result', 'yellow') + f': {test_result}')
        
        if test_result['pehe_out'] and test_result['pehe_in'] > 0:
            results['ate_in'].append(test_result['ate_in'])
            results['pehe_in'].append(test_result['pehe_in'])
            results['ate_out'].append(test_result['ate_out'])
            results['pehe_out'].append(test_result['pehe_out'])

        treated_ratios.append(config['treated_ratio'])
        control_ratios.append(config['control_ratio'])

        if config['stop']:
            break                
        config['start_order'] += 1

    logger.info('\nTreated ratios:{}\nControl ratios:{}'.format(treated_ratios,control_ratios))
    logger.info('\nThe average treated ratio is: {}, control ratio: {}'
                ''.format(np.mean(treated_ratios),np.mean(control_ratios)))

    return results
