"""
CheMeleon pretrained D-MPNN encoder (Chemprop) + a readout head from models/readouts.py.
"""
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from models.readouts import build_readout
from rdkit import Chem
from chemprop.data.collate import BatchMolGraph
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from chemprop.nn import BondMessagePassing
from chemprop.nn.agg import MeanAggregation, SumAggregation


# Mol = Molecule
class MolGraphDataset(Dataset):
    """
    Loades a frame, extracts SMILES, calculates the Mol object, 
    using the featuriser turns it into a MolGraph that CheMeleon uses as input; 
    all Molgraphs stored in self.graphs
    """

    def __init__(self, frame, targets, featurizer):
        self.featurizer = featurizer
        self.graphs = []
        for smiles in frame.SMILES:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                raise ValueError(f'Invalid SMILES: {smiles}')
            self.graphs.append(featurizer(mol))
        self.y = frame.reindex(columns=targets).to_numpy(dtype=np.float32)

    # these are needed for the torch DataLoader
    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, i):
        return self.graphs[i], self.y[i]


class MolGraphCollator:
    """
    Takes the list of items and returns a dict with inputs (batched) and outputs
    """

    def __call__(self, items):
        graphs, y = zip(*items)
        return {'bmg': BatchMolGraph(list(graphs)),
                'y': torch.tensor(np.stack(y))}


class CheMeleonModel(nn.Module):
    def __init__(self, cfg, readout, n_targets, data_dir, device):
        super().__init__()
       
        self.cfg = cfg
        self._device = torch.device(device)
        self.featurizer = SimpleMoleculeMolGraphFeaturizer()

        # load the checkpoint, initialise a network and put in the pretrained parameters
        ckpt = torch.load(cfg.checkpoint, map_location='cpu', weights_only=True)
        hparams = ckpt['hyper_parameters']
        self.message_passing = BondMessagePassing(**hparams)
        self.message_passing.load_state_dict(ckpt['state_dict'])

        print(f'CheMeleon loaded: d_h={hparams["d_h"]}, depth={hparams.get("depth")}', flush=True)

        aggregations = {'mean': MeanAggregation, 'sum': SumAggregation}
        self.aggregation = aggregations[cfg.aggregation]()

        if cfg.freeze_encoder:
            self.message_passing.requires_grad_(False)

        self.readout = build_readout(readout, hparams['d_h'], n_targets)
        self.to(self._device)

    # All of the below basically copied from Atom_jepa_py apart from forward
    @property
    def device(self):
        return self._device

    def train(self, mode=True):
        super().train(mode)
        if self.cfg.freeze_encoder:
            self.message_passing.eval()  
        return self

    def fit_preprocessing(self, train):
        pass  # we dont need any

    def loader(self, frame, targets, batch_size, shuffle=False):
        return DataLoader(MolGraphDataset(frame, targets, self.featurizer),
                          batch_size=batch_size, shuffle=shuffle,
                          collate_fn=MolGraphCollator(), num_workers=0)

    def param_groups(self):
        groups = [{'params': list(self.readout.parameters()), 'lr': self.cfg.readout_lr}]
        if not self.cfg.freeze_encoder:
            groups.append({'params': list(self.message_passing.parameters()),
                           'lr': self.cfg.encoder_lr})
        return groups

    def forward(self, batch):
        bmg = batch['bmg']
        bmg.to(self.device) 
        atom_hiddens = self.message_passing(bmg)          # message passing
        embedding = self.aggregation(atom_hiddens, bmg.batch)  # aggregate to a vector representation
        return self.readout(embedding)  # put it through readout head

