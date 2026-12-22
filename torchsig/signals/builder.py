"""Base classes and shared helpers for generating TorchSig signals."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from torchsig.utils.abstractions import HierarchicalMetadataObject

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torchsig.signals.signal_types import Signal

__all__ = ["BaseSignalGenerator", "ConcatSignalGenerator"]


def _draw_signal_params(generator: Any) -> tuple[int | float, int, int]:
    """Draw sample rate, signal length, and bandwidth from generator metadata."""
    sample_rate = generator["sample_rate"]
    num_iq_samples_signal = generator.random_generator.integers(
        low=generator["signal_duration_in_samples_min"],
        high=generator["signal_duration_in_samples_max"] + 1,
    )
    bandwidth = generator.random_generator.integers(
        low=generator["bandwidth_min"],
        high=generator["bandwidth_max"] + 1,
    )
    return sample_rate, num_iq_samples_signal, bandwidth


def _sweep_modulator_kwargs(generator: Any) -> dict[str, int | None]:
    """Return configured chirp symbol bounds as modulator keyword arguments."""
    try:
        sweep_min = generator["samples_per_symbol_min"]
    except (AttributeError, KeyError):
        sweep_min = None
    try:
        sweep_max = generator["samples_per_symbol_max"]
    except (AttributeError, KeyError):
        sweep_max = None
    if sweep_min is None and sweep_max is None:
        return {}
    return {"samples_per_symbol_min": sweep_min, "samples_per_symbol_max": sweep_max}


def _format_repr(instance: Any, *fields: tuple[str, Any]) -> str:
    """Format shared metadata-based representations without changing field order."""
    repr_str = f"{instance.__class__.__name__}("
    for name, value in fields:
        if value is not None:
            repr_str += f"{name}={value}, "
    return repr_str + ")"


class BaseSignalGenerator(HierarchicalMetadataObject):
    """Defines a callable object which takes no arguments and returns a Signal.

    Takes a metadata object in init to specify values for things like min and max bandwidth.

    Attributes:
        metadata: A metadata object to be used in signal generation.
        transforms: Transforms to be applied to generated signals before returning them in the __call__() method
    """

    def __init__(self, transforms: list[Any] | None = None, **kwargs: dict[str, Any]) -> None:
        """Initializes Signal Builder.

        Args:
            transforms: List of transforms to be applied to generated signals before returning them in the __call__() method
            **kwargs: Additional keyword arguments to pass to the parent class (HierarchicalMetadataObject)
        """
        self.transforms = [] if transforms is None else transforms
        self.required_metadata_fields: list[str] = list(getattr(type(self), "required_metadata_fields", ()))
        HierarchicalMetadataObject.__init__(self, **kwargs)

    def set_default_class_name(self, name: str) -> None:
        """Sets the class_name to name if there wasn't already a class name set.

        Args:
            name: The class name to set if no class name exists.
        """
        if not hasattr(self, "class_name"):
            self["class_name"] = name

    def set_required_metadata_fields(self, fields: Sequence[str] | None = None) -> None:
        """Set metadata keys that must be present before signal generation."""
        if fields is None:
            fields = (
                "sample_rate",
                "bandwidth_min",
                "bandwidth_max",
                "signal_duration_in_samples_min",
                "signal_duration_in_samples_max",
            )
        self.required_metadata_fields = list(fields)

    def copy(
        self,
        *,
        preserve_parent: bool = True,
    ) -> BaseSignalGenerator:
        """Create a deep copy of the signal generator.

        Creates a new signal generator with copied metadata and transform
        instances. By default, the copy retains the same parent metadata
        relationship as the original, but this can be disabled to create a
        detached copy.

        Args:
            preserve_parent: If ``True`` (default), preserve the parent
                relationship in the copied object. If ``False``, the copy
                is created without a parent.

        Returns:
            A new signal generator with copied metadata and transforms.
        """
        cpy = HierarchicalMetadataObject.copy(
            self,
            preserve_parent=preserve_parent,
        )
        cpy.transforms = [transform.copy() if hasattr(transform, "copy") else transform for transform in self.transforms]
        return cpy

    def validate_metadata_fields(self) -> None:
        """Validates that all required metadata fields are present.

        Throws an exception if required_metadata_fields are not filled.
        Does nothing if no required metadata fields are configured.

        Raises:
            TypeError: If any required metadata field names are not strings.
            ValueError: If any required metadata fields are missing.
        """
        required_keys = tuple(self.required_metadata_fields)
        for key in required_keys:
            if not isinstance(key, str):
                raise TypeError("Could not validate metadata; all required metadata field names should be strings")
        try:
            self.require_metadata(*required_keys)
        except AttributeError as err:
            missing_key = next(key for key in required_keys if not self.explain_metadata(key).found)
            raise ValueError(f"{self.__class__.__name__} missing required metadata key: {missing_key!r}. Resolution: {err}") from err

    def __call__(self) -> Signal:
        """Generates a new signal and applies all transforms.

        Returns:
            The generated signal after applying all transforms.
        """
        new_signal = self.generate()  # generate the signal
        new_signal.add_parent(self, register=False)  # transient parent link
        if hasattr(self, "class_name"):
            new_signal["class_name"] = self.class_name  # if a class_name is given, it will override any class_name already in signal.metadata
        for transform in self.transforms:  # apply all transforms
            new_signal = transform(new_signal)
        return new_signal

    def __repr__(self) -> str:
        """Returns a string representation of the SignalGenerator.

        Returns:
            A string representation showing the class name, metadata, and transforms.
        """
        return _format_repr(self, ("metadata", self._metadata), ("transforms", self.transforms))

    def generate(self) -> Signal:
        """Generates a new signal.

        This method must be implemented by subclasses.

        Returns:
            A new Signal object.

        Raises:
            NotImplementedError: If the method is not implemented by a subclass.
        """
        raise NotImplementedError("Subclasses must implement 'generate'")


class ConcatSignalGenerator(BaseSignalGenerator):
    """A Signal Generator that wraps other signal generators and returns one of their outputs at random when called.

    This generator randomly selects one of the provided signal generators and returns its output.
    Each wrapped signal generator must be a valid BaseSignalGenerator instance.

    Attributes:
        signal_generators: List of BaseSignalGenerator instances to choose from.
        random_generator: Random number generator used to select a signal generator.
    """

    def __init__(self, signal_generators: list[BaseSignalGenerator], **kwargs: dict[str, Any]) -> None:
        """Initializes the ConcatSignalGenerator.

        Args:
            signal_generators: List of BaseSignalGenerator instances to wrap.
            **kwargs: Additional keyword arguments to pass to the parent class.

        Raises:
            TypeError: If any of the signal_generators are not BaseSignalGenerator instances.
        """
        BaseSignalGenerator.__init__(self, **kwargs)

        for signal_generator in signal_generators:
            if not isinstance(signal_generator, BaseSignalGenerator):
                raise TypeError("signal_generator must be type BaseSignalGenerator.")

        self.signal_generators = signal_generators

        for signal_generator in self.signal_generators:
            signal_generator.add_parent(self)

    def copy(
        self,
        *,
        preserve_parent: bool = True,
    ) -> ConcatSignalGenerator:
        """Create a deep copy of the concatenated signal generator.

        Creates a new ``ConcatSignalGenerator`` with copied metadata,
        transforms, and child signal generators. By default, the copy
        retains the same parent metadata relationship as the original,
        but this can be disabled to create a detached copy.

        Args:
            preserve_parent: If ``True`` (default), preserve the parent
                relationship in the copied object. If ``False``, the copy
                is created without a parent.

        Returns:
            A new ``ConcatSignalGenerator`` with copied metadata,
            transforms, and signal generators.
        """
        copied_signal_generators = [signal_generator.copy(preserve_parent=False) for signal_generator in self.signal_generators]

        return ConcatSignalGenerator(
            signal_generators=copied_signal_generators,
            transforms=[transform.copy() if hasattr(transform, "copy") else transform for transform in self.transforms],
            parent=self.parent if preserve_parent else None,
            seed=self.rng_seed,
            metadata=self._metadata.copy(),
        )

    def validate_metadata_fields(self) -> bool:
        """Validates metadata fields for all wrapped signal generators.

        Calls validate_metadata_fields() on each wrapped signal generator.

        Returns:
            bool: True if all validations pass.

        Raises:
            ValueError: If any of the wrapped signal generators are missing required metadata fields.
        """
        for generator in self.signal_generators:
            generator.validate_metadata_fields()
        return True

    def __repr__(self) -> str:
        """Returns a string representation of the ConcatSignalGenerator.

        Returns:
            A string representation showing the class name, metadata, and signal generators.
        """
        return _format_repr(self, ("metadata", self._metadata), ("signal_generators", self.signal_generators))

    def generate(self) -> Signal:
        """Generates a signal by randomly selecting one of the wrapped generators.

        Returns:
            Signal: The output of a randomly selected signal generator.
        """
        return self.random_generator.choice(self.signal_generators)()
