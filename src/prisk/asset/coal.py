import numpy as np

from prisk.asset import ProducingAsset


class CoalMine(ProducingAsset):
    def __init__(self, product, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.product = product
        # Mines have no technical minimum load: they can operate at any capacity
        self.capacity_factor = 0
        self._lower_bound_lead_time = 1
        self._upper_bound_lead_time = 3
        self._transportation_lead_time = 3
        self.production_pipeline = np.zeros(self._upper_bound_lead_time + 1)

