'''
Named registries for swappable model stages.

Every stage of the pipeline (periphery, central, observer, task) has a
registry that maps a short name (as used in experiment configs) to a class.
Backends register with a decorator::

    @PERIPHERY.register('verhulst2018')
    class Verhulst2018(PeripheryBackend):
        ...

and are built from config with ``PERIPHERY.create('verhulst2018', **params)``.
Built-in backends are imported lazily, the first time they are requested, so
a backend with heavy or missing dependencies (e.g., TensorFlow for CoNNear)
does not break ``import cgsim``. Packages outside cgsim can add backends
through the ``cgsim.<stage>`` entry-point groups.
'''
from importlib import import_module
from importlib.metadata import entry_points


class Registry:
    '''
    Mapping of backend names to classes for one pipeline stage.

    Parameters
    ----------
    stage : str
        Name of the stage (e.g., 'periphery'). Also the suffix of the entry
        point group, ``cgsim.<stage>``.
    builtin : dict of str -> str, optional
        Names of built-in backends mapped to "module:attribute".
    '''

    def __init__(self, stage, builtin=None):
        self.stage = stage
        self._classes = {}
        self._lazy = dict(builtin or {})
        self._entry_points_loaded = False

    def register(self, name):
        '''
        Class decorator that registers a backend under ``name``.
        '''
        def decorator(cls):
            old = self._classes.get(name)
            # A reloaded module re-registers a class with the same qualified
            # name; replace it. A different class under the same name is a
            # genuine conflict.
            if old is not None and old is not cls and \
                    (old.__module__, old.__qualname__) != (cls.__module__, cls.__qualname__):
                raise ValueError(f'{self.stage} backend {name!r} is already registered')
            self._classes[name] = cls
            cls.registry_name = name
            return cls
        return decorator

    def _load_entry_points(self):
        if self._entry_points_loaded:
            return
        self._entry_points_loaded = True
        for ep in entry_points(group=f'cgsim.{self.stage}'):
            self._lazy.setdefault(ep.name, ep.value)

    def get(self, name):
        '''
        Return the class registered under ``name``, importing it if needed.
        '''
        if name in self._classes:
            return self._classes[name]
        self._load_entry_points()
        if name not in self._lazy:
            raise KeyError(f'Unknown {self.stage} backend {name!r}; available: {self.available()}')
        module_name, attr = self._lazy[name].split(':')
        module = import_module(module_name)
        cls = getattr(module, attr)
        # Importing the module normally registers the class via the decorator;
        # register here as well for entry points that skip the decorator.
        self._classes.setdefault(name, cls)
        return self._classes[name]

    def create(self, name, **params):
        '''
        Instantiate backend ``name`` with keyword parameters from a config.
        '''
        return self.get(name)(**params)

    def available(self):
        '''
        Sorted names of all known backends, whether or not imported yet.
        '''
        self._load_entry_points()
        return sorted(set(self._classes) | set(self._lazy))

    def __contains__(self, name):
        return name in self.available()

    def __repr__(self):
        return f'<Registry {self.stage}: {", ".join(self.available())}>'


PERIPHERY = Registry('periphery', {
    'verhulst2018': 'cgsim.periphery.verhulst2018:Verhulst2018',
    'connear': 'cgsim.periphery.connear:CoNNear',
    'bruce2018': 'cgsim.periphery.bruce2018:Bruce2018',
})

CENTRAL = Registry('central', {
    'sfie': 'cgsim.central.sfie:SFIE',
    'carney_ic': 'cgsim.central.carney:CarneyIC',
    'dau1997': 'cgsim.central.dau1997:Dau1997',
    'casp': 'cgsim.central.casp:CASP',
    'chi_ru_shamma': 'cgsim.central.strf:ChiRuShamma',
})

OBSERVER = Registry('observer', {
    'template': 'cgsim.observer.template:TemplateObserver',
    'linear': 'cgsim.observer.linear:LinearObserver',
})

EVOKED = Registry('evoked', {
    'unitary_kernels': 'cgsim.evoked:UnitaryKernels',
})

TASK = Registry('task', {
    'fm': 'cgsim.stimuli.fm:FMDetection',
    'am': 'cgsim.stimuli.am:AMDetection',
    'stm': 'cgsim.stimuli.stm:STMDetection',
})
