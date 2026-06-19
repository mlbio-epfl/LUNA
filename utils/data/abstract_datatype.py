import pytorch_lightning as pl
from torch.utils.data import DataLoader


class AbstractDataModule(pl.LightningDataModule):
    def __init__(self, cfg, train_dataset, val_dataset, test_dataset):
        super().__init__()
        self.cfg = cfg
        self.train_dataset = train_dataset
        self.validation_dataset = val_dataset
        self.test_dataset = test_dataset

    def train_dataloader(self):
        return self._create_dataloader(self.train_dataset, self.cfg.train.batch_size)

    def val_dataloader(self):
        if self.validation_dataset is None:
            return DataLoader([])
        return self._create_dataloader(
            self.validation_dataset,
            self.cfg.validation.batch_size,
        )

    def test_dataloader(self):
        return self._create_dataloader(self.test_dataset, self.cfg.test.batch_size)

    def _create_dataloader(self, dataset, batch_size):
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=32,
            pin_memory=getattr(self.cfg.dataset, "pin_memory", False),
            collate_fn=self.collate,
            multiprocessing_context="fork",
        )


class AbstractDatasetInfos:
    def __init__(self, cfg):
        self.cfg = cfg
        self.statistics = None
        self.num_cell_class = None
        self.cell_class_decoder = None
        self.num_genes = None


class Statistics:
    def __init__(
        self,
        num_cell_class,
        num_genes,
        num_cell_to_region_mapping_dict,
        cell_class_decoder,
    ):
        self.num_cell_class = num_cell_class
        self.cell_class_decoder = cell_class_decoder
        self.num_cell_to_region_mapping_dict = num_cell_to_region_mapping_dict
        self.num_genes = num_genes
