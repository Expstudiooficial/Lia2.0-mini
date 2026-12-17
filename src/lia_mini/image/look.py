"""Scene description shared by every renderer."""
from dataclasses import dataclass, field, asdict


@dataclass
class Look:
    scene: str = "landscape"          # landscape | city | space | abstract | object
    terrain: str = "alpine"           # alpine hills dunes mesa island volcano plains
    relief: float = 1.0
    water: float = 0.0                # 0 none .. 1 ocean
    trees: str = "none"               # none conifer broadleaf
    tree_density: float = 0.0
    snow: float = 0.0                 # 0 none .. 1 everything high is white
    season: str = "summer"
    sun_elev: float = 32.0
    sun_azim: float = 150.0           # 0 = ahead of camera, 180 = behind camera
    turbidity: float = 1.0
    cloud_cover: float = 0.4
    cloud_style: str = "cumulus"
    fog: float = 0.012
    stars: float = 0.0
    moon: bool = False
    aurora: float = 0.0
    rain: float = 0.0
    snowfall: float = 0.0
    exposure: float = 1.0
    saturation: float = 1.0
    contrast: float = 1.0
    tint: tuple = (1.0, 1.0, 1.0)     # multiplicative colour grade (warm >1 red)
    shadow_tint: tuple = (0.0, 0.0, 0.0)
    bloom: float = 0.25
    grain: float = 0.012
    vignette: float = 0.25
    cam_height: float = 2.4
    horizon: float = 0.42             # fraction from top of the frame
    fov: float = 62.0
    mood: str = "neutral"
    hue: float = 0.0                  # abstract/space hue offset 0..1
    palette: str = ""
    subject: str = ""
    style: str = ""                   # sub style for abstract / city / space / object
    extras: dict = field(default_factory=dict)

    def as_dict(self):
        return asdict(self)
