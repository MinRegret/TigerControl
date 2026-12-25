"""Planner interface and shared controller helpers."""

from tigercontrol.controllers.core import action_loss, policy_loss, quad_loss, update_noise


class Planner(object):

    def get_action(self, x, replan=False, horizon=None):
        """ Description: returns action based on input state x """
        raise NotImplementedError

    def update_parameters(self, **kwargs):
        # update parameters according to given loss and update rule
        raise NotImplementedError

    def __str__(self):
        return '<{} instance>'.format(type(self).__name__)
        
    def __repr__(self):
        return self.__str__()
