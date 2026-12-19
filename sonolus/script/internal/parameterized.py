from weakref import WeakValueDictionary, ref


class _Key:
    __slots__ = ("__weakref__", "value")

    def __init__(self, value):
        self.value = value

    def __hash__(self):
        return hash(self.value)

    def __eq__(self, other):
        return self.value is other.value or self.value == other.value


class ParameterizedClasses[T]:
    """Keep the class for each parameter as long as it is in use."""

    def __init__(self):
        self._classes: WeakValueDictionary[ref[_Key], type[T]] = WeakValueDictionary()

    def get(self, value) -> type[T] | None:
        key = _Key(value)
        return self._classes.get(ref(key))

    def setdefault(self, value, cls: type[T]) -> type[T]:
        # The parameter itself can lead back to the class through a closure or a module's globals.
        # Let the class own the key. Even parameters that cannot be weakly referenced can then be collected.
        key = _Key(value)
        # Use a name that cannot be a record field, even after name mangling.
        setattr(cls, "<parameter key>", key)
        return self._classes.setdefault(ref(key), cls)
