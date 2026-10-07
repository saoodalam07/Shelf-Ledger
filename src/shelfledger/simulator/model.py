"""The vocabulary of the simulator: what people do (the truth) and how well the sensors see it.

A `Visit` is a script of what one person really does. The engine plays the script in a fake
store and tells the real ledger only what imperfect cameras and trackers would report. The
script is the ground truth the referee later compares the ledger against.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields

# ---------------------------------------------------------------- what people do


@dataclass(frozen=True)
class Pick:
    """Take `qty` units of a product off its rack."""

    at: float  # seconds after the visit began
    sku: str
    qty: int = 1


@dataclass(frozen=True)
class PutBack:
    """Give units back. `wrong_lane` names the product whose rack they are left on
    (misplaced); None means the product's own rack."""

    at: float
    sku: str
    qty: int = 1
    wrong_lane: str | None = None


@dataclass(frozen=True)
class Browse:
    """Stand at a rack without taking anything (a bystander the tracker might confuse)."""

    at: float
    sku: str
    duration: float = 20.0


@dataclass(frozen=True)
class Pay:
    """Pay at the counter. `lines` is what the bill says, which can be less than what the
    person holds. With `for_group` the bill also covers the rest of the group (one trolley)."""

    at: float
    lines: tuple[tuple[str, int], ...]
    for_group: bool = False


@dataclass(frozen=True)
class Exit:
    at: float


Step = Pick | PutBack | Browse | Pay | Exit


@dataclass(frozen=True)
class Visit:
    visit_id: str
    arrive: float  # seconds after the store opened
    steps: tuple[Step, ...]
    label: str  # the scenario that produced it
    group: str | None = None  # people sharing one trolley and one bill

    @property
    def key(self) -> str:
        """Units are judged per group: one person may pay for the whole trolley."""
        return self.group or self.visit_id

    @property
    def exit_at(self) -> float:
        return self.arrive + max(step.at for step in self.steps)


# ------------------------------------------------------------ how well sensors see


def _probability(name: str, value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1, got {value}")


@dataclass(frozen=True)
class NoiseConfig:
    """How imperfect the sensors and staff are. All probabilities are between 0 and 1."""

    tracker_separation: float = (
        1.0  # 1 = the taker always scores far above bystanders; 0 = a coin flip
    )
    tracker_dropout: float = 0.0  # the real taker is missing from the candidate list
    camera_miss: float = 0.0  # the camera does not notice a change on the rack
    camera_delay_s: float = 2.0  # seconds between the change and the camera's report
    count_error: float = 0.0  # the camera reports a count that is one unit wrong
    track_split: float = 0.0  # the tracker loses a person and starts a new anonymous track
    handoff: float = 0.0  # after losing a person the tracker recognises them and says so
    handoff_wrong: float = 0.0  # ...but links the lost track to a different person instead
    bill_link: float = 1.0  # the counter links a person's earlier tracks to the bill
    putback_detect: float = 1.0  # a put-back is linked to the person who did it
    misplace_detect: float = 1.0  # a unit left on the wrong rack is recognised as such
    staff_find: float = 1.0  # staff find and return a flagged misplaced unit on their round
    phantom_sighting: float = 0.0  # the camera reports a misplaced item that is not there
    # the trolley camera and the cashier (only used when the simulator runs with carts)
    cart_miss: float = 0.0  # a unit in the trolley is not noticed by the trolley camera
    cart_confuse: float = 0.0  # the camera names the wrong product (sometimes very sure)
    cart_unknown: float = 0.0  # the camera sees an item it cannot name
    cart_unsure: float = 0.0  # right product, but the camera is only fairly sure
    cart_count_error: float = 0.0  # the camera counts one unit too many, very sure
    cashier_accuracy: float = 1.0  # a flagged line is handled correctly (else a blind tap)

    def __post_init__(self) -> None:
        for f in fields(self):
            if f.name != "camera_delay_s":
                _probability(f.name, getattr(self, f.name))
        if not 0.0 <= self.camera_delay_s <= 30.0:
            raise ValueError("camera_delay_s must be between 0 and 30 seconds")

    @classmethod
    def perfect(cls) -> NoiseConfig:
        return cls()

    @classmethod
    def realistic(cls) -> NoiseConfig:
        return cls(
            tracker_separation=0.8,
            tracker_dropout=0.03,
            camera_miss=0.03,
            count_error=0.01,
            track_split=0.05,
            handoff=0.7,
            handoff_wrong=0.02,
            bill_link=0.9,
            putback_detect=0.9,
            misplace_detect=0.85,
            staff_find=0.9,
            phantom_sighting=0.03,
            cart_miss=0.03,
            cart_confuse=0.03,
            cart_unknown=0.03,
            cart_unsure=0.08,
            cart_count_error=0.02,
            cashier_accuracy=0.97,
        )

    @classmethod
    def harsh(cls) -> NoiseConfig:
        return cls(
            tracker_separation=0.5,
            tracker_dropout=0.1,
            camera_miss=0.1,
            count_error=0.05,
            track_split=0.15,
            handoff=0.4,
            handoff_wrong=0.05,
            bill_link=0.7,
            putback_detect=0.7,
            misplace_detect=0.6,
            staff_find=0.7,
            phantom_sighting=0.10,
            cart_miss=0.10,
            cart_confuse=0.08,
            cart_unknown=0.08,
            cart_unsure=0.20,
            cart_count_error=0.06,
            cashier_accuracy=0.90,
        )


@dataclass(frozen=True)
class Product:
    name: str
    price: int
    opening: int


CATALOG: tuple[Product, ...] = (
    Product("Lays Masala 30g", 30, 60),
    Product("Dairy Milk", 120, 40),
    Product("Noodles", 35, 60),
    Product("Cola 500ml", 90, 50),
    Product("Biscuits", 25, 80),
    Product("Soap", 60, 30),
)


@dataclass
class VisitOutcome:
    """What really happened to one visit, filled in as the engine plays it."""

    visit: Visit
    held: dict[str, int] = field(default_factory=dict)  # units in hand right now
    held_at_exit: dict[str, int] = field(default_factory=dict)
    exited: bool = False
    review_units: int = 0  # units the ledger opened a review for at this person's exit
    review_items: tuple[tuple[str, int], ...] = ()
    review_entry_ids: tuple = ()
