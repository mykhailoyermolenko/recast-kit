"""Portable render settings; importing this module never initializes CUDA."""
from dataclasses import asdict, dataclass

WAN_COMMIT = '78fe19576bb06be96c2375e088574a262a300edb'
POSE_COMMIT = '519c7f54cb972e7f92684213b7ef6c3e05a8f3b2'
SCHEMA_VERSION = 1
SUBJECT_RGB = (0, 0, 255)


@dataclass(frozen=True)
class RenderSettings:
    fps: int = 16
    steps: int = 8
    guidance: float = 1.0
    shift: float = 1.0
    lora_alpha: float = 1.0
    fast_lora: bool = True
    segment_len: int = 81
    overlap: int = 5
    seed: int = 12345
    offload: bool = True
    t5_cpu: bool = False
    composite: bool = True

    def __post_init__(self):
        if self.fps <= 0 or self.steps <= 0:
            raise ValueError('fps and steps must be positive')
        if self.segment_len < 5 or self.segment_len % 4 != 1:
            raise ValueError('segment_len must be 4k+1 and at least 5')
        if self.overlap <= 0 or self.overlap >= self.segment_len or self.overlap % 4 != 1:
            raise ValueError('overlap must be 4k+1 and smaller than segment_len')
        if self.guidance < 1 or self.shift <= 0 or self.lora_alpha < 0:
            raise ValueError('invalid sampling or adapter settings')

    def to_dict(self):
        return asdict(self)
