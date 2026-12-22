"""3D physics layer for the football simulation.

Wraps PyBullet for rigid-body dynamics: players move as kinematic
capsules driven by RL policies, the ball is a dynamic sphere that
rolls, bounces and is kicked by impulses.
"""
