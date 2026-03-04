from model.attack._covis_base import CoVisBase


class CoVis_Popular(CoVisBase):
    def __init__(self, conf, training_set, test_set):
        super(CoVis_Popular, self).__init__(conf, training_set, test_set, default_anchor_policy="popular")
