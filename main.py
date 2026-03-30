import argparse
import numpy as np
import optuna
from causally.start.quick_start import run_casual
from causally.config.configurator import Config
from logging import getLogger

def objective(trial, args):
    config = Config(args=args)
    config['end_order'] = 3
    config['start_order'] = 1

    # Optuna suggestions based on feedback (Narrowed down for PEHE_IN < 1.9)
    lamb1 = trial.suggest_float('lamb1', 0.1, 0.5, log=True)
    repre_layer_sizes = trial.suggest_int('repre_layer_sizes', 5, 20)
    pred_layer_sizes = trial.suggest_int('pred_layer_sizes', 60, 100)
    epoch = trial.suggest_int('epoch', 150, 300, step=50)
    lr = trial.suggest_float('lr', 0.02, 0.05, log=True)
    width = trial.suggest_float('width', 1.0, 3.0)

    # Map suggestions to TSPF configurations
    config['repre_obs_layer_sizes'] = [repre_layer_sizes]
    config['repre_rct_layer_sizes'] = [repre_layer_sizes]
    config['pre_tre_rct_layer_size'] = [pred_layer_sizes]
    config['pre_con_rct_layer_size'] = [pred_layer_sizes]
    config['pre_tre_obs_layer_size'] = [pred_layer_sizes]
    config['pre_con_obs_layer_size'] = [pred_layer_sizes]
    config['epochs1'] = epoch
    config['epochs2'] = epoch
    config['learning_rate1'] = lr
    config['learning_rate2'] = lr
    config['alpha'] = lamb1
    config['beta'] = width

    results = run_casual(config=config)
    
    # We want to minimize PEHE_IN
    mean_pehe_in = np.mean(results['pehe_in'])
    return mean_pehe_in

def stop_early_callback(study, trial):
    # Stop tuning if PEHE_IN drops below 1.85 to be safe
    if study.best_value < 1.85:
        study.stop()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-m', '--model', type=str, default='TSPF',
                      help='The model for estimating casual effect')
    parser.add_argument('-d', '--dataset', type=str, default='IHDP',
                      help='The dataset.')

    args, _ = parser.parse_known_args()

    logger = getLogger()
    
    study = optuna.create_study(direction='minimize')
    study.optimize(lambda trial: objective(trial, args), n_trials=300, callbacks=[stop_early_callback])
    
    print('Number of finished trials: ', len(study.trials))
    print('Best trial:')
    trial = study.best_trial

    print('Value (PEHE_IN): ', trial.value)
    print('Params: ')
    for key, value in trial.params.items():
        print(f'    {key}: {value}')

    # Rerun the best configuration to log final detailed results
    config = Config(args=args)
    config['end_order'] = 3
    config['start_order'] = 1
    config['repre_obs_layer_sizes'] = [trial.params['repre_layer_sizes']]
    config['repre_rct_layer_sizes'] = [trial.params['repre_layer_sizes']]
    config['pre_tre_rct_layer_size'] = [trial.params['pred_layer_sizes']]
    config['pre_con_rct_layer_size'] = [trial.params['pred_layer_sizes']]
    config['pre_tre_obs_layer_size'] = [trial.params['pred_layer_sizes']]
    config['pre_con_obs_layer_size'] = [trial.params['pred_layer_sizes']]
    config['epochs1'] = trial.params['epoch']
    config['epochs2'] = trial.params['epoch']
    config['learning_rate1'] = trial.params['lr']
    config['learning_rate2'] = trial.params['lr']
    config['alpha'] = trial.params['lamb1']
    config['beta'] = trial.params['width']

    results = run_casual(config=config)
    
    logger.info('\n{}'.format(results))

    info = '\n[{},{}]\n'.format(args.model,args.dataset)
    for key in results:
        mean = round(np.mean(results[key]),5)
        std = round(np.std(results[key],ddof=1),5)
        info += 'The {} metric: {}±{}\n'.format(key.upper(),mean,std)
        
    info += 'done!'
    logger.info('\n'+info)

