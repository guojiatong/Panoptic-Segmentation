"""Require complete source datasets and record bounded storage before GPU work."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from joint_data import JointDataset, encode_label

WORK = Path(os.environ['JOINT_WORK'])


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    deliver = json.loads((WORK / 'manifests/deliver_preparation.json').read_text())
    kitti = json.loads((WORK / 'manifests/kitti_preparation_complete.json').read_text())
    assert deliver['manifest_counts'] == {'train': 3983, 'val': 2005}
    assert kitti['ready'] and (kitti['train'], kitti['val']) == (5000, 500)
    archive = json.loads((WORK / 'manifests/kitti_archive.json').read_text())
    assert archive['members'] == 16500
    archives = {path.name: path.stat().st_size for path in (WORK / 'archives').iterdir() if path.is_file()}
    assert not any(name.endswith(('.part', '.tmp', '.central')) for name in archives)
    assert sum(archives.values()) <= 30_000_000_000, 'Compressed dataset budget exceeded'
    assert archives['DELIVER.tar.gz'] == deliver['archive_bytes']
    assert archives['kitti_subset.zip'] == archive['bytes']
    stats = json.loads((WORK / 'manifests/kitti_stats.json').read_text())['kitti']
    audit = {'compressed_bytes': sum(archives.values()), 'archives': archives, 'datasets': {}}
    for domain, counts in {'deliver': (3983, 2005), 'kitti': (5000, 500)}.items():
        splits = {}
        ids = {}
        for split, count in zip(('train', 'val'), counts):
            manifest = WORK / f'manifests/{domain}_{split}.json'
            records = json.loads(manifest.read_text())
            ids[split] = {record['id'] for record in records}
            assert len(records) == len(ids[split]) == count
            for record in records:
                for key in ('rgb', 'lidar', 'label'):
                    path = Path(record[key]).resolve()
                    assert path.is_relative_to(WORK / 'data') and path.is_file()
            kwargs = {'lidar_mean': stats['mean'], 'lidar_std': stats['std']} if domain == 'kitti' else {}
            dataset = JointDataset(records, domain, train=(split == 'train'), **kwargs)
            samples = []
            for index in np.linspace(0, count - 1, 8, dtype=int):
                with Image.open(records[index]['label']) as image:
                    encoded = encode_label(np.array(image), domain)
                assert (encoded != 255).any(), records[index]['id']
                item = dataset[int(index)]
                samples.append({'id': item['id'], 'shape': list(item['rgb'].shape),
                                'valid_label_pixels': int((item['label'] != 255).sum())})
            splits[split] = {'count': count, 'manifest_sha256': sha256(manifest), 'sample_checks': samples}
        assert not ids['train'] & ids['val'], f'{domain} split overlap'
        audit['datasets'][domain] = splits
    audit['extracted_bytes'] = sum(path.stat().st_size for path in (WORK / 'data').rglob('*') if path.is_file())
    temporary = WORK / 'manifests/prepared_data_check.json.tmp'
    temporary.write_text(json.dumps(audit, indent=2) + '\n')
    temporary.replace(WORK / 'manifests/prepared_data_check.json')
    print(json.dumps(audit, indent=2), flush=True)
    print('SOURCE DATA CHECK: PASS', flush=True)


if __name__ == '__main__':
    main()
