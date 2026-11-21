'''
Speech in noise (placeholder).

Speech-in-noise identification is planned but deferred until the speech
tokens are available. The class below fixes the intended interface but is
deliberately NOT registered in :data:`cgsim.registry.TASK`, so configs cannot
select it by accident.
'''
from .base import DetectionTask


_MESSAGE = ('Speech-in-noise stimuli are not implemented yet: the speech tokens '
            'are not available. This task will be added once they are.')


class SpeechInNoise(DetectionTask):
    '''
    Placeholder for a speech-in-noise task (adaptive variable: SNR in dB).

    Every method raises NotImplementedError until speech tokens are
    available.
    '''

    variable = 'snr_db'
    variable_units = 'dB SNR'
    increasing_is_easier = True

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(_MESSAGE)

    def _config(self):
        raise NotImplementedError(_MESSAGE)

    def reference(self, token):
        raise NotImplementedError(_MESSAGE)

    def target(self, value, token):
        raise NotImplementedError(_MESSAGE)

    def analysis_window(self):
        raise NotImplementedError(_MESSAGE)
