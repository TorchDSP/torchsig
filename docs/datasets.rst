Datasets
====================

There are two main types of datasets: :class:`torchsig.datasets.datasets.TorchSigIterableDataset` and :class:`torchsig.datasets.datasets.StaticTorchSigDataset`.

`TorchSigIterableDataset` is for generating synthetic data in memory (infinitely).

To then save a dataset to disk, use a :class:`torchsig.utils.writer.DatasetCreator` which accepts a `TorchSigIterableDataset` object.

`StaticTorchSigDataset` (:class:`torchsig.datasets.StaticTorchSigDataset`) is for loading a saved dataset from disk.
Samples can be accessed in any order and previously generated samples are accessible.

Note: If a `TorchSigIterableDataset` is written to disk with no transforms and target transforms, it is considered `raw`.
Otherwise, it is considered `processed`.
`raw` means when the dataset is loaded back in using a `StaticTorchSigDataset` object, users can define transforms and target transforms to be applied.
When a `processed` dataset is loaded back in, users cannot define any transforms and target transform to be applied.


.. contents:: Datasets
    :local:


SNR calibration in generated datasets
-------------------------------------

For each component, TorchSig takes the mean linear STFT power over the sampled
time frames at each frequency and uses the strongest resulting bin. The
component's ``snr_db`` is that bin's power in dB relative to ``noise_power_db``.
The background uses the mean linear power over all sampled bins and frames.
For colored backgrounds this is a global reference. Calibration occurs before
frequency placement, mixing and sample-level transforms.

Earlier generators averaged dB values. Regenerating data with the same seed
and settings can therefore change IQ amplitudes, especially for swept or
intermittent components. Previously saved samples retain their original scaling.


Base Classes
---------------------

TorchSig Datasets
**********************
.. automodule:: torchsig.datasets.datasets
    :members:
    :no-index:
    :undoc-members:
    :show-inheritance:
