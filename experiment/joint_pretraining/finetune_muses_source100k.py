"""Fine-tune the completed 100k joint-source backbone with the unchanged MUSES recipe."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import transfer_runtime
import torch
import muses_support as support

WORK = Path(os.environ['JOINT_WORK'])
recipe = support.recipe


def worker(options):
    recipe.GPU_COUNT = options.num_gpus
    recipe.CONFIG = str(WORK / 'reference/configs/muses/swin/cafuser_swin_tiny_bs8_180k_muses_clre.yaml')
    transfer_runtime.install_pq_fix()
    cfg = recipe.config_for_run(options.output, options.weights)
    support.verify_config(cfg)
    recipe.verify_splits(WORK / 'reference/splits')
    trainer = support.ManagedSwinTraining(cfg)
    try:
        trainer.resume_or_load(resume=options.resume)
        assert set(trainer.model.module.modalities) == set(recipe.SENSORS)
        if not options.resume:
            support.verify_backbone(trainer, options.weights)
        elif recipe.comm.is_main_process():
            trainer.loss_and_checkpoint.restore_outputs(trainer.start_iter)
        if options.preflight:
            from detectron2.evaluation.evaluator import inference_context
            from detectron2.utils.events import EventStorage
            with EventStorage(0) as storage:
                for iteration in range(12):
                    trainer.iter = iteration
                    trainer.run_step()
                    storage.step()
            assert trainer.optimizer.state
            eval_cfg = cfg.clone()
            eval_cfg.defrost()
            eval_cfg.DATALOADER.NUM_WORKERS = 0
            eval_cfg.freeze()
            with inference_context(trainer.model.module), torch.no_grad():
                sample = next(iter(trainer.build_test_loader(eval_cfg, recipe.VALIDATION_DATASET)))
                trainer.model.module(sample)
            loss = trainer.validation_loss(limit=options.num_gpus)
            torch.cuda.synchronize()
            peaks = recipe.comm.all_gather(torch.cuda.max_memory_reserved() / 2**30)
            if recipe.comm.is_main_process():
                (options.output / 'preflight_result.json').write_text(json.dumps({
                    'passed': True, 'gpus': options.num_gpus, 'global_batch': 8,
                    'validation_loss': loss, 'peak_reserved_gib': peaks}, indent=2) + '\n')
                print('JOINT-BACKBONE MUSES PREFLIGHT: PASS', flush=True)
            return
        recipe.LOGGER.info('Joint-source backbone -> MUSES: 1500 train / 250 val, batch 8, 100k; GPUs=%s', options.num_gpus)
        if trainer.start_iter < trainer.max_iter:
            trainer.train()
        recipe.comm.synchronize()
        selected = recipe.DetectionCheckpointer(trainer.model).load(
            str(options.output / 'model_best.pth'), checkpointables=[])
        best_iteration = selected['iteration'] + 1
        del selected
        scores = trainer.test(cfg, trainer.model.module)
        loss = trainer.validation_loss()
        if recipe.comm.is_main_process():
            metrics = {key: float(value) for key, value in recipe.flatten_results_dict(scores).items()}
            recipe.write_atomic(options.output / 'best_evaluation.json', json.dumps({
                'checkpoint': 'model_best.pth', 'iteration': best_iteration, 'scenes': 250,
                'validation_total_loss': loss, **metrics}, indent=2) + '\n')
    finally:
        support.close_loader(trainer)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--resume', action='store_true')
    options = parser.parse_args()
    if options.preflight and options.resume:
        parser.error('--preflight and --resume cannot be combined')
    options.num_gpus = torch.cuda.device_count()
    assert options.num_gpus in (2, 4), 'Exactly 2 or 4 allocated GPUs required'
    options.output = options.output.resolve()
    assert options.output.is_relative_to(WORK / 'runs')
    options.weights = WORK / 'extensions/source_100k/checkpoints/joint_backbone_100k.pth'
    audit = json.loads((WORK / 'extensions/source_100k/manifests/joint_backbone_transfer_100k.json').read_text())
    assert audit['completed_iterations'] == 100000, 'Source pretraining did not finish'
    assert support.sha256(options.weights) == audit['sha256']
    assert audit['sha256'] == 'a4a0a7bfd2a11f4b9d0311271785a09f9f80cba64498dbdd5f42344afad1a3d4'
    assert audit['backbone_entries'] == 189 and audit['only_backbone'] is True
    assert set(audit['datasets']) == {'deliver', 'kitti'} and audit['global_batch'] == 8
    initialization = json.loads((WORK / 'manifests/imagenet_initialization.json').read_text())
    assert audit['initialization_sha256'] == initialization['converted_sha256']
    input_paths = [Path(__file__), WORK / 'muses_support.py', WORK / 'transfer_runtime.py',
                   WORK / 'activate.sh', WORK / 'finetune_muses_source100k.qsub',
                   WORK / 'extensions/source_100k/manifests/joint_backbone_transfer_100k.json',
                   *sorted((WORK / 'reference/scripts').glob('*.py')),
                   *sorted((WORK / 'reference/configs').rglob('*.yaml')),
                   *sorted((WORK / 'reference/splits').glob('*.json'))]
    provenance = {'source_backbone_sha256': audit['sha256'],
                  'source_initialization_sha256': audit['initialization_sha256'],
                  'source_continuation': audit['continuation'],
                  'source_iterations': 100000, 'target_iterations': 100000, 'global_batch': 8,
                  'inputs': {str(path): support.sha256(path) for path in input_paths}}
    if options.resume:
        assert (options.output / 'model_last.pth').is_file()
        assert json.loads((options.output / 'transfer_provenance.json').read_text()) == provenance, \
            'Resume source artifact or training implementation changed'
        recipe.write_atomic(options.output / 'last_checkpoint', 'model_last.pth\n')
    else:
        assert not options.output.exists() or not any(options.output.iterdir()), 'Fresh run output must be empty'
    options.output.mkdir(parents=True, exist_ok=True)
    if not options.resume:
        (options.output / 'transfer_provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    recipe.train_net.launch(worker, options.num_gpus, dist_url='auto', args=(options,))
