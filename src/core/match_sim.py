import random
import math
from collections import deque

# Max distance (metres) a shot is realistically attempted from is defined
# on the Pitch (shooting_range).

# RL action space (discrete). Returned by an RL policy and injected into
# choose_event() so a learned agent can decide what to do with the ball.
ACTION_SHOOT = 0
ACTION_PASS_FWD = 1
ACTION_PASS_MID = 2
ACTION_PASS_BACK = 3
ACTION_DRIBBLE = 4
ACTION_HOLD = 5  # safe pass / keep possession

ACTION_NAMES = {
    ACTION_SHOOT: "shoot",
    ACTION_PASS_FWD: "pass forward",
    ACTION_PASS_MID: "pass midfield",
    ACTION_PASS_BACK: "pass back",
    ACTION_DRIBBLE: "dribble",
    ACTION_HOLD: "hold",
}

# --------------------------------------------------------------------------


class Pitch:
    def __init__(self):
        self.length = 105
        self.width = 68

        self.center = (52.5, 34)

        self.home_goal = (0, 34)
        self.away_goal = (105, 34)

        self.penalty_box_length = 16.5
        self.penalty_box_width = 40.3

        self.center_circle_radius = 9.15

        # max distance a shot is realistically attempted from
        self.shooting_range = 30


def distance(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def clamp(value, low, high):
    return max(low, min(high, value))


class Player:
    def __init__(self, name, shooting, passing, dribbling, goalkeeping=0,
                 role="MID", line=0.5, width=34, max_speed=1.2):
        self.name = name
        self.shooting = shooting
        self.passing = passing
        self.dribbling = dribbling
        self.goalkeeping = goalkeeping

        # role: "GK", "DEF", "FWD" — drives base positioning behaviour
        self.role = role

        # base_line: how far up the pitch this player sits, 0 = own
        # goal line, 1 = opponent goal line. width: fixed y lane.
        self.base_line = line
        self.base_width = width

        self.max_speed = max_speed  # meters moved per tick

        self.position = (0, 0)
        self.target_position = (0, 0)

        self.goals = 0
        self.assists = 0
        self.shots = 0
        self.completed_passes = 0
        self.failed_passes = 0
        self.distance_covered = 0.0


class Team:
    def __init__(self, name, players, goalkeeper, attacking_goal, defending_goal):
        self.name = name
        self.players = players
        self.goalkeeper = goalkeeper

        self.attacking_goal = attacking_goal
        self.defending_goal = defending_goal

        self.goals = 0
        self.shots = 0
        self.shots_on_target = 0
        self.shots_off_target = 0
        self.completed_passes = 0
        self.failed_passes = 0
        self.possession_minutes = 0

    def all_players(self):
        return self.players + [self.goalkeeper]

    def place_formation(self):
        own_x = self.defending_goal[0]
        opp_x = self.attacking_goal[0]

        for p in self.players:
            x = own_x + (opp_x - own_x) * p.base_line
            p.position = (x, p.base_width)

        self.goalkeeper.position = (own_x + (opp_x - own_x) * 0.03, 34)


class Match:
    TICKS_PER_MINUTE = 4

    def __init__(self, home, away, quiet=False):
        self.pitch = Pitch()

        self.home = home
        self.away = away

        self.home.place_formation()
        self.away.place_formation()

        self.minute = 0
        self.home_goals = 0
        self.away_goals = 0

        self.quiet = quiet
        # team that kicks off the match; the other team kicks off the
        # second half after ends are swapped
        self._kickoff_team = random.choice([home, away])
        self.possession = self._kickoff_team
        self.ball_position = self.pitch.center
        self.ball_carrier = self.closest_to_ball(self.possession)

        self.finished = False
        self._tick_accumulator = 0

        # last few commentary lines, for an on-screen ticker
        self.commentary_log = deque(maxlen=8)

        # set when the first half ends; the front end pauses the match
        self.half_time = False

        # --- RL hooks -------------------------------------------------
        # policy(obs, team) -> action int; when set and the team in
        # possession is policy_team, the agent's action decides the event.
        self.policy = None
        self.policy_team = None
        # set by the RL env right before advance_minute() when the
        # learning team is in possession; cleared after use.
        self.forced_action = None
        self.forced_pass_role = None

    def commentary(self, text):
        line = f"{self.minute:02d}' {text}"
        if not self.quiet:
            print(line)
        self.commentary_log.append(line)

    def switch_possession(self):
        self.possession = self.away if self.possession == self.home else self.home

    def opponent_of(self, team):
        return self.away if team == self.home else self.home

    def random_outfield_player(self, team):
        return random.choice(team.players)

    def closest_to_ball(self, team):
        return min(team.all_players(), key=lambda p: distance(p.position, self.ball_position))

    def move_player(self, player, target, fraction=1.0):
        step_x = (target[0] - player.position[0]) * fraction
        step_y = (target[1] - player.position[1]) * fraction

        step_dist = math.hypot(step_x, step_y)
        if step_dist > player.max_speed:
            scale = player.max_speed / step_dist
            step_x *= scale
            step_y *= scale

        new_pos = (player.position[0] + step_x, player.position[1] + step_y)
        new_pos = (clamp(new_pos[0], 0, self.pitch.length),
                   clamp(new_pos[1], 0, self.pitch.width))

        player.distance_covered += distance(player.position, new_pos)
        player.position = new_pos

    # ------------------------------------------------------------------
    # off-ball movement
    # ------------------------------------------------------------------

    def desired_position(self, player, team):
        """Where a player wants to be this tick, given role, ball
        location, and possession phase. GK handled separately."""
        own_x, opp_x = team.defending_goal[0], team.attacking_goal[0]
        direction = 1 if opp_x > own_x else -1

        in_possession = team == self.possession

        # push the team's shape up the pitch when attacking, drop it
        # off when defending
        line_shift = 0.15 if in_possession else -0.08
        if in_possession and player.role == "FWD":
            # forwards push into the penalty area once the ball is in
            # the final third, creating a target for forward passes
            ball_progress = (self.ball_position[0] - own_x) * direction
            if ball_progress > self.pitch.length * 0.6:
                line_shift = 0.30
        line = clamp(player.base_line + line_shift, 0.05, 0.95)
        target_x = own_x + (opp_x - own_x) * line

        # pressing: when defending, players within ~20m of the ball
        # step toward it to close down the carrier
        ball_dist = distance(player.position, self.ball_position)
        if not in_possession and ball_dist < 20:
            pull = clamp((20 - ball_dist) / 20, 0, 1) * 0.4
            target_x = target_x + (self.ball_position[0] - target_x) * pull
            target_y = player.base_width + (self.ball_position[1] - player.base_width) * pull
        else:
            # hold width, but drift slightly toward the ball's side of
            # the pitch to support / cover passing lanes
            target_y = player.base_width + (self.ball_position[1] - player.base_width) * 0.15

        target_x = clamp(target_x, 0, self.pitch.length)
        target_y = clamp(target_y, 0, self.pitch.width)
        return target_x, target_y

    def apply_spacing(self, player, team, target):
        """Nudge target away from teammates who are already close, so
        players don't collapse onto the same spot."""
        tx, ty = target
        for mate in team.players:
            if mate is player:
                continue
            d = distance(mate.position, target)
            if d < 6 and d > 0:
                push = (target[0] - mate.position[0], target[1] - mate.position[1])
                scale = (6 - d) / 6
                tx += push[0] * scale * 0.5
                ty += push[1] * scale * 0.5
        return clamp(tx, 0, self.pitch.length), clamp(ty, 0, self.pitch.width)

    def update_goalkeeper(self, team):
        gk = team.goalkeeper
        own_x = team.defending_goal[0]
        box_depth = self.pitch.penalty_box_length

        gk_x = own_x + (6 if own_x == 0 else -6)
        gk_x = clamp(gk_x, 0, self.pitch.length)

        # shift a little along the goal line toward the ball, capped
        # so the keeper never strays far from goal
        gk_y = clamp(self.ball_position[1], 34 - box_depth, 34 + box_depth)

        self.move_player(gk, (gk_x, gk_y))

    def tick(self):
        """Advance off-ball movement for every player by one tick. The
        ball carrier is skipped here — dribbling/passing move them."""
        for team in (self.home, self.away):
            self.update_goalkeeper(team)
            for player in team.players:
                if player is self.ball_carrier:
                    continue
                target = self.desired_position(player, team)
                target = self.apply_spacing(player, team, target)
                self.move_player(player, target)

    # ------------------------------------------------------------------
    # events
    # ------------------------------------------------------------------

    def simulate_pass(self, pass_role=None):
        team = self.possession
        opponent = self.opponent_of(team)

        passer = self.closest_to_ball(team)

        own_x = team.defending_goal[0]
        opp_x = team.attacking_goal[0]
        direction = 1 if opp_x > own_x else -1

        # When an RL agent requests a specific role, pick the best
        # available teammate of that role; otherwise fall back to the
        # forward-biased random selection.
        if pass_role:
            candidates = [p for p in team.players
                          if p is not passer and p.role == pass_role]
            if not candidates:
                candidates = [p for p in team.players if p is not passer]
        else:
            candidates = [p for p in team.players if p is not passer]

        if pass_role:
            # directed pass: choose the closest eligible teammate of that
            # role to the ball (most likely to keep possession)
            receiver = min(candidates,
                           key=lambda p: distance(p.position, passer.position))
        else:
            # forward-biased random receiver
            weights = []
            for p in candidates:
                progress = (p.position[0] - own_x) * direction
                weights.append(0.3 + 2.0 * progress / self.pitch.length)
            receiver = random.choices(candidates, weights=weights, k=1)[0]

        pass_distance = distance(passer.position, receiver.position)

        distance_penalty = (pass_distance / self.pitch.length) * 30

        # a defender closing the passer down makes the pass harder
        nearest_opponent = self.closest_to_ball(opponent)
        pressure = distance(passer.position, nearest_opponent.position)
        pressure_penalty = clamp((6.0 - pressure) / 6.0, 0.0, 1.0) * 15.0

        success_chance = (passer.passing - distance_penalty - pressure_penalty) / 100
        success = random.random() < max(success_chance, 0.05)

        if success:
            passer.completed_passes += 1
            team.completed_passes += 1
            self.ball_position = receiver.position
            self.ball_carrier = receiver
            self.commentary(
                f"{passer.name} plays a {pass_distance:.1f}m pass to {receiver.name}."
            )
        else:
            passer.failed_passes += 1
            team.failed_passes += 1
            interceptor = self.closest_to_ball(opponent)
            self.ball_position = interceptor.position
            self.ball_carrier = interceptor
            self.commentary(
                f"{passer.name}'s {pass_distance:.1f}m pass is intercepted by {interceptor.name}."
            )
            self.switch_possession()

    def simulate_dribble(self):
        team = self.possession
        dribbler = self.closest_to_ball(team)
        nearest_opponent = self.closest_to_ball(self.opponent_of(team))

        pressure = distance(dribbler.position, nearest_opponent.position)
        pressure_penalty = clamp((5.0 - pressure) / 5.0, 0.0, 1.0) * 20.0
        success_chance = (dribbler.dribbling - pressure_penalty) / 100
        success = random.random() < max(success_chance, 0.05)

        step = 3 + dribbler.dribbling / 100 * 5
        direction = 1 if team.attacking_goal[0] > dribbler.position[0] else -1
        target = (dribbler.position[0] + direction * step, dribbler.position[1])
        target = (clamp(target[0], 0, self.pitch.length), dribbler.position[1])

        if success:
            self.move_player(dribbler, target, 1.0)
            self.ball_position = dribbler.position
            self.ball_carrier = dribbler
            self.commentary(f"{dribbler.name} beats his marker and drives forward.")
        else:
            self.commentary(f"{dribbler.name} loses possession.")
            defender = self.closest_to_ball(self.opponent_of(team))
            self.ball_position = defender.position
            self.ball_carrier = defender
            self.switch_possession()

    def simulate_shot(self):
        attacking = self.possession
        defending = self.opponent_of(attacking)

        shooter = self.closest_to_ball(attacking)
        keeper = defending.goalkeeper

        shot_distance = distance(shooter.position, attacking.attacking_goal)

        shooter.shots += 1
        attacking.shots += 1

        self.commentary(f"{shooter.name} shoots from {shot_distance:.1f}m!")

        # --- conversion factors ---------------------------------------
        # distance: sharp drop-off beyond the edge of the box
        distance_factor = clamp(1.0 - (shot_distance / 28.0) ** 1.5, 0.05, 1.0)
        # a defender next to the shooter cuts conversion down
        nearest_defender = self.closest_to_ball(defending)
        pressure = distance(shooter.position, nearest_defender.position)
        pressure_factor = clamp(pressure / 6.0, 0.2, 1.0)
        # keeper quality directly reduces conversion
        keeper_factor = clamp(1.5 - keeper.goalkeeping / 100.0, 0.35, 1.0)

        goal_probability = clamp(
            (shooter.shooting / 100.0)
            * distance_factor
            * pressure_factor
            * keeper_factor,
            0.02,
            0.85,
        )

        if random.random() < goal_probability:
            shooter.goals += 1
            attacking.goals += 1
            attacking.shots_on_target += 1

            if attacking == self.home:
                self.home_goals += 1
            else:
                self.away_goals += 1

            self.commentary(
                f"GOAL! {shooter.name} scores! "
                f"({self.home.name} {self.home_goals}-{self.away_goals} {self.away.name})"
            )

            self.ball_position = self.pitch.center
            self.switch_possession()
            self.ball_carrier = self.closest_to_ball(self.possession)
        else:
            # not a goal: either a save (on target) or off target
            if random.random() < 0.35:
                attacking.shots_on_target += 1
                self.commentary(f"{keeper.name} makes the save from {shooter.name}.")
                self.ball_position = keeper.position
                self.ball_carrier = keeper
                self.switch_possession()
            else:
                attacking.shots_off_target += 1
                if random.random() < 0.70:
                    self.commentary(f"{shooter.name}'s shot goes wide. Goal kick.")
                    self.ball_position = keeper.position
                    self.ball_carrier = keeper
                    self.switch_possession()
                else:
                    self.commentary(
                        f"{shooter.name}'s shot is blocked by {nearest_defender.name}."
                    )
                    self.ball_position = nearest_defender.position
                    self.ball_carrier = nearest_defender
                    self.switch_possession()

    def choose_event(self, team):
        shooter = self.closest_to_ball(team)
        shot_distance = distance(shooter.position, team.attacking_goal)

        weights = {"pass": 60, "dribble": 30, "shot": 10}

        # only realistically shoot from within shooting range
        if shot_distance > self.pitch.shooting_range:
            weights["shot"] = 0
            weights["dribble"] += 5
            weights["pass"] += 5
        # inside shooting range the side looks to shoot; the closer to
        # goal, the more shoot-heavy the choices become
        elif shot_distance < self.pitch.penalty_box_length:
            weights = {"pass": 20, "dribble": 20, "shot": 60}
        else:
            weights = {"pass": 40, "dribble": 20, "shot": 40}

        events = list(weights.keys())
        w = list(weights.values())
        return random.choices(events, weights=w, k=1)[0]

    def swap_ends(self):
        """Teams change ends at half time: attacking and defending goals
        flip, formations reset, and the team that did not kick off the
        match kicks off the second half."""
        self.home.attacking_goal, self.home.defending_goal = (
            self.home.defending_goal, self.home.attacking_goal)
        self.away.attacking_goal, self.away.defending_goal = (
            self.away.defending_goal, self.away.attacking_goal)

        self.home.place_formation()
        self.away.place_formation()

        self.possession = (self.away if self._kickoff_team is self.home
                           else self.home)
        self.ball_position = self.pitch.center
        self.ball_carrier = self.closest_to_ball(self.possession)
        self.commentary("Second half kick-off.")

    # ------------------------------------------------------------------
    # minute / frame API
    # ------------------------------------------------------------------

    def play(self):
        print(f"\nKick Off! {self.home.name} vs {self.away.name}\n")

        for _ in range(1, 91):
            self.advance_minute()

        print("\n========== FULL TIME ==========")
        print(f"{self.home.name} {self.home_goals}-{self.away_goals} {self.away.name}")
        print("===============================\n")

        self.print_stats()

    def advance_minute(self):
        """Resolve one in-game minute: off-ball ticks, then the minute's
        event. Called by play() and by the Pygame front end via update()."""
        self.minute += 1
        self.possession.possession_minutes += 1

        for _ in range(self.TICKS_PER_MINUTE):
            self.tick()

        self.ball_carrier = self.closest_to_ball(self.possession)

        event, pass_role = self.decide_event(self.possession)
        self.forced_action = None
        self.forced_pass_role = None

        if event == "pass":
            self.simulate_pass(pass_role=pass_role)
        elif event == "dribble":
            self.simulate_dribble()
        else:
            self.simulate_shot()

        if self.minute == 45:
            if not self.quiet:
                print("\n========== HALF TIME ==========")
                print(
                    f"Score: {self.home.name} {self.home_goals}-{self.away_goals} {self.away.name}"
                )
                print("================================\n")
            self.half_time = True
            self.swap_ends()

        if self.minute >= 90:
            self.finished = True

    def decide_event(self, team):
        """Pick this minute's event. If an RL policy is active for this
        team and a forced action was set by the environment, use it;
        otherwise fall back to the heuristic choose_event(). Returns
        (event, pass_role) where pass_role is None unless the event is a
        pass the agent wants directed at a specific role."""
        if (self.policy is not None and team is self.policy_team
                and self.forced_action is not None):
            action = self.forced_action
            self.forced_action = None
            role = self.forced_pass_role
            self.forced_pass_role = None
            if action == ACTION_SHOOT:
                return "shot", None
            if action == ACTION_DRIBBLE:
                return "dribble", None
            if action == ACTION_HOLD:
                return "pass", "MID"
            return "pass", {ACTION_PASS_FWD: "FWD",
                            ACTION_PASS_MID: "MID",
                            ACTION_PASS_BACK: "DEF"}.get(action, "MID")

        event = self.choose_event(team)
        return event, None

    def update(self):
        """One rendering-frame's worth of simulation work. Cheap and
        safe to call every Pygame frame: it only does real simulation
        work (a full minute) once enough ticks have accumulated."""
        if self.finished:
            return

        self._tick_accumulator += 1
        if self._tick_accumulator >= self.TICKS_PER_MINUTE:
            self._tick_accumulator = 0
            self.advance_minute()
        else:
            self.tick()

    # ------------------------------------------------------------------
    # statistics
    # ------------------------------------------------------------------

    def print_stats(self):
        total_possession = self.home.possession_minutes + self.away.possession_minutes

        if total_possession > 0:
            home_pos = self.home.possession_minutes / total_possession * 100
            away_pos = self.away.possession_minutes / total_possession * 100
        else:
            home_pos = away_pos = 0.0

        print("MATCH STATISTICS")
        print("-" * 35)

        print("Shots")
        print(f"{self.home.name:<15}: {self.home.shots} ({self.home.shots_on_target} on target)")
        print(f"{self.away.name:<15}: {self.away.shots} ({self.away.shots_on_target} on target)\n")

        print("Completed Passes")
        print(f"{self.home.name:<15}: {self.home.completed_passes}")
        print(f"{self.away.name:<15}: {self.away.completed_passes}\n")

        print("Failed Passes")
        print(f"{self.home.name:<15}: {self.home.failed_passes}")
        print(f"{self.away.name:<15}: {self.away.failed_passes}\n")

        print("Possession")
        print(f"{self.home.name:<15}: {home_pos:.1f}%")
        print(f"{self.away.name:<15}: {away_pos:.1f}%\n")

        print("Distance Covered (m)")
        for p in self.home.players + [self.home.goalkeeper] + self.away.players + [self.away.goalkeeper]:
            print(f"{p.name:<15}: {p.distance_covered:.0f}")
        print()

        print("Goalscorers")
        for p in self.home.players + self.away.players:
            if p.goals:
                print(f"{p.name}: {p.goals}")


def create_match(quiet=False):
    """Build the Barcelona vs Madrid match as a callable factory so
    importing this module (e.g. from a Pygame front end) doesn't
    immediately kick off a 90-minute console simulation.

    Set quiet=True to suppress the per-minute commentary (useful for
    headless / batch simulations)."""
    pitch = Pitch()

    # 4-4-2: base_line 0 = own goal line, 1 = opponent goal line.
    # Widths spread across the pitch so passing lanes exist.
    home_players = (
        # defence
        [
            Player("Araujo", 66, 74, 70, role="DEF", line=0.18, width=12, max_speed=1.1),
            Player("Kounde", 70, 80, 74, role="DEF", line=0.18, width=30, max_speed=1.15),
            Player("Christensen", 68, 76, 68, role="DEF", line=0.18, width=46, max_speed=1.1),
            Player("Balde", 64, 78, 80, role="DEF", line=0.18, width=58, max_speed=1.15),
        ]
        # midfield
        + [
            Player("Pedri", 78, 91, 88, role="MID", line=0.50, width=14, max_speed=1.3),
            Player("De Jong", 80, 86, 84, role="MID", line=0.50, width=34, max_speed=1.3),
            Player("Gavi", 72, 84, 86, role="MID", line=0.50, width=54, max_speed=1.3),
            Player("Olmo", 80, 82, 85, role="MID", line=0.50, width=64, max_speed=1.3),
        ]
        # attack
        + [
            Player("Messi", 95, 94, 97, role="FWD", line=0.78, width=30, max_speed=1.4),
            Player("Raphinha", 84, 80, 88, role="FWD", line=0.78, width=44, max_speed=1.4),
        ]
    )

    away_players = (
        [
            Player("Carvajal", 68, 78, 76, role="DEF", line=0.18, width=12, max_speed=1.1),
            Player("Rudiger", 70, 74, 70, role="DEF", line=0.18, width=30, max_speed=1.1),
            Player("Alaba", 72, 82, 78, role="DEF", line=0.18, width=46, max_speed=1.15),
            Player("Mendy", 64, 76, 82, role="DEF", line=0.18, width=58, max_speed=1.15),
        ]
        + [
            Player("Valverde", 82, 84, 86, role="MID", line=0.50, width=14, max_speed=1.3),
            Player("Tchouameni", 68, 85, 72, role="MID", line=0.50, width=34, max_speed=1.25),
            Player("Camavinga", 74, 84, 85, role="MID", line=0.50, width=54, max_speed=1.3),
            Player("Bellingham", 82, 88, 86, role="MID", line=0.50, width=64, max_speed=1.35),
        ]
        + [
            Player("Mbappe", 94, 84, 94, role="FWD", line=0.78, width=30, max_speed=1.45),
            Player("Vinicius", 88, 82, 94, role="FWD", line=0.78, width=44, max_speed=1.45),
        ]
    )

    home_keeper = Player("Ter Stegen", 0, 0, 0, goalkeeping=92, role="GK",
                         line=0.03, width=34, max_speed=0.9)
    away_keeper = Player("Courtois", 0, 0, 0, goalkeeping=94, role="GK",
                         line=0.03, width=34, max_speed=0.9)

    home = Team(
        "Barcelona", home_players, home_keeper,
        attacking_goal=pitch.away_goal, defending_goal=pitch.home_goal,
    )
    away = Team(
        "Madrid", away_players, away_keeper,
        attacking_goal=pitch.home_goal, defending_goal=pitch.away_goal,
    )

    return Match(home, away, quiet=quiet)


if __name__ == "__main__":
    # Running this file directly still gives you the original
    # console simulation, exactly as before.
    create_match().play()
