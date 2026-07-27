import random
import math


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

    def __init__(self, home, away):
        self.pitch = Pitch()

        self.home = home
        self.away = away

        self.home.place_formation()
        self.away.place_formation()

        self.minute = 0
        self.home_goals = 0
        self.away_goals = 0

        self.possession = random.choice([home, away])
        self.ball_position = self.pitch.center
        self.ball_carrier = self.closest_to_ball(self.possession)

        self.finished = False
        self._tick_accumulator = 0

    def commentary(self, text):
        print(f"{self.minute:02d}' {text}")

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
        new_pos = (clamp(new_pos[0], 0, self.pitch.length), clamp(new_pos[1], 0, self.pitch.width))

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

    def simulate_pass(self):
        team = self.possession
        opponent = self.opponent_of(team)

        passer = self.closest_to_ball(team)
        receiver = self.random_outfield_player(team)

        while receiver == passer:
            receiver = self.random_outfield_player(team)

        pass_distance = distance(passer.position, receiver.position)

        distance_penalty = (pass_distance / self.pitch.length) * 30
        success_chance = (passer.passing - distance_penalty) / 100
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

        success = random.random() < dribbler.dribbling / 100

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

        distance_penalty = (shot_distance / self.pitch.shooting_range) * 20

        shot_score = shooter.shooting - distance_penalty + random.randint(-10, 10)
        save_score = keeper.goalkeeping + random.randint(-10, 10)

        if shot_score > save_score:
            shooter.goals += 1
            attacking.goals += 1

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
            self.commentary(f"{keeper.name} makes the save.")
            self.ball_position = keeper.position
            self.ball_carrier = keeper

    def choose_event(self, team):
        shooter = self.closest_to_ball(team)
        shot_distance = distance(shooter.position, team.attacking_goal)

        weights = {"pass": 60, "dribble": 30, "shot": 10}

        if shot_distance > self.pitch.shooting_range:
            weights["shot"] = 0
            weights["dribble"] += 5
            weights["pass"] += 5

        events = list(weights.keys())
        w = list(weights.values())
        return random.choices(events, weights=w, k=1)[0]

    def play(self):
        print(f"\nKick Off! {self.home.name} vs {self.away.name}\n")

        for minute in range(1, 91):
            self.advance_minute()

        print("\n========== FULL TIME ==========")
        print(f"{self.home.name} {self.home_goals}-{self.away_goals} {self.away.name}")
        print("===============================\n")

        self.print_stats()

    # ------------------------------------------------------------------
    # frame/tick-oriented API (for a Pygame or other real-time renderer)
    # ------------------------------------------------------------------

    def advance_minute(self):
        """Run exactly one in-game minute: off-ball movement ticks,
        then resolve the minute's event. This is what play() calls in
        a loop, and it's also what a renderer's game loop should call
        once it has advanced enough real time to cover a minute."""
        self.minute += 1
        self.possession.possession_minutes += 1

        if self.minute == 45:
            print("\n========== HALF TIME ==========")
            print(
                f"Score: {self.home.name} {self.home_goals}-{self.away_goals} {self.away.name}"
            )
            print("================================\n")

        for _ in range(self.TICKS_PER_MINUTE):
            self.tick()

        self.ball_carrier = self.closest_to_ball(self.possession)

        event = self.choose_event(self.possession)

        if event == "pass":
            self.simulate_pass()
        elif event == "dribble":
            self.simulate_dribble()
        else:
            self.simulate_shot()

        if self.minute >= 90:
            self.finished = True

    def update(self):
        """One rendering-frame's worth of simulation work. Cheap and
        safe to call every Pygame frame: it only does real simulation
        work (a full minute) once enough ticks have accumulated, so
        the match plays out smoothly instead of jumping a whole
        minute per frame."""
        if self.finished:
            return

        self._tick_accumulator += 1
        if self._tick_accumulator >= self.TICKS_PER_MINUTE:
            self._tick_accumulator = 0
            self.advance_minute()
        else:
            self.tick()

    def print_stats(self):
        total_possession = self.home.possession_minutes + self.away.possession_minutes

        home_pos = self.home.possession_minutes / total_possession * 100
        away_pos = self.away.possession_minutes / total_possession * 100

        print("MATCH STATISTICS")
        print("-" * 35)

        print("Shots")
        print(f"{self.home.name:<15}: {self.home.shots}")
        print(f"{self.away.name:<15}: {self.away.shots}\n")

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


def create_match():
    """Build the same Barcelona vs Madrid match the original script
    hard-coded at import time, but as a callable factory so importing
    this module (e.g. from a Pygame front end) doesn't immediately
    kick off a 90-minute console simulation."""
    pitch = Pitch()

    # base_line: 0 = own goal line, 1 = opponent goal line. Roughly a
    # 2-outfield "1 defender + 1 forward" shape for now.
    home_players = [
        Player("Messi", 95, 94, 97, role="FWD", line=0.65, width=44),
        Player("Pedri", 78, 91, 88, role="DEF", line=0.35, width=24),
    ]

    away_players = [
        Player("Mbappe", 94, 84, 94, role="FWD", line=0.65, width=24),
        Player("Bellingham", 82, 88, 86, role="DEF", line=0.35, width=44),
    ]

    home_keeper = Player("Ter Stegen", 0, 0, 0, goalkeeping=92, role="GK")
    away_keeper = Player("Courtois", 0, 0, 0, goalkeeping=94, role="GK")

    home = Team(
        "Barcelona", home_players, home_keeper,
        attacking_goal=pitch.away_goal, defending_goal=pitch.home_goal,
    )
    away = Team(
        "Madrid", away_players, away_keeper,
        attacking_goal=pitch.home_goal, defending_goal=pitch.away_goal,
    )

    return Match(home, away)


if __name__ == "__main__":
    # Running this file directly still gives you the original
    # console simulation, exactly as before.
    create_match().play()