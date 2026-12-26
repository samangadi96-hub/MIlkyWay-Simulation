"""Catalog metadata for the exploration program (no invented physical models)."""
from dataclasses import dataclass

@dataclass(frozen=True)
class MissionInfo:
    id: str; number: int; title: str; category: str; description: str; duration: int; difficulty: str; status: str

_RAW = (
 ("sgr_a",1,"JOURNEY INTO SAGITTARIUS A*","Black Hole","Cinematic approach to the Galactic Centre.",52,"Explorer","available"),
 ("s2",2,"RIDE WITH S2","Black Hole","Follow S2 around Sagittarius A*.",90,"Advanced","available"),
 ("lensing",3,"GRAVITATIONAL LENSING","Black Hole","Observe spacetime curvature, Einstein rings, and warped accretion light.",55,"Advanced","available"),
 ("horizon",4,"EVENT HORIZON EXPLORER","Black Hole","Skim past the ISCO (3 Rs) and photon sphere (1.5 Rs).",50,"Advanced","available"),
 ("arms",5,"EXPLORE THE SPIRAL ARMS","Galactic","Sweep along the Milky Way's major spiral arms from the inner bar outward.",65,"Explorer","available"),
 ("overview",6,"GALACTIC OVERVIEW","Galactic","Orbit the full Milky Way disk to survey its bar, bulge, and spiral structure.",60,"Explorer","available"),
 ("plane",7,"BEYOND THE GALACTIC PLANE","Galactic","Ascend vertically above the disk and dive through the midplane to view its thickness.",55,"Explorer","available"),
 ("core",8,"GALACTIC CORE DISCOVERY","Galactic","Dive from the galactic bar into the dense, luminous central bulge.",60,"Advanced","available"),
 ("binary",9,"BINARY STAR CHASE","Stellar Evolution","Requires reusable binary-star component.",60,"Advanced","requires modelling"),
 ("supernova",10,"SUPERNOVA EXPERIENCE","Stellar Evolution","Requires labelled illustrative stellar-evolution sequence.",65,"Advanced","requires modelling"),
 ("star_death",11,"DEATH OF A STAR","Stellar Evolution","Requires labelled illustrative stellar-evolution sequence.",60,"Explorer","requires modelling"),
 ("globular",12,"GLOBULAR CLUSTER EXPEDITION","Stellar Evolution","Requires globular-cluster component.",65,"Explorer","requires modelling"),
 ("dust_lane",13,"CROSS A GALACTIC DUST LANE","Deep Space","Travel through a spiral arm's obscuring interstellar medium.",62,"Explorer","available"),
 ("birthplace",14,"BIRTHPLACE OF STARS","Deep Space","Descend into the Milky Way's star-forming nebulae and molecular clouds.",58,"Explorer","available"),
 ("interstellar",15,"INTERSTELLAR VOYAGE","Deep Space","Requires local-star / Solar-System scale component.",70,"Explorer","requires modelling"),
 ("oort",16,"EDGE OF THE SOLAR SYSTEM","Deep Space","Requires Solar-System and illustrative Oort-cloud component.",70,"Advanced","requires modelling"),
 ("merger",17,"MILKY WAY VS ANDROMEDA","Advanced","Requires labelled illustrative Andromeda/merger component.",75,"Advanced","requires modelling"),
 ("andromeda",18,"MILKY WAY FROM ANDROMEDA","Advanced","Pull back to a Local Group perspective.",70,"Advanced","available"),
)
MISSIONS = tuple(MissionInfo(*row) for row in _RAW)
