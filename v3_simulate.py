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

        # max distance a shot is realistically attempted from
        self.shooting_range = 30


def distance(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


class Player:
    def __init__(self, name, shooting, passing, dribbling, goalkeeping=0, position=(0, 0)):
        self.name = name
        self.shooting = shooting
        self.passing = passing
        self.dribbling = dribbling
        self.goalkeeping = goalkeeping

        self.position = position  # (x, y) on pitch, meters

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

        # which goal this team is trying to score in / defending
        self.attacking_goal = attacking_goal
        self.defending_goal = defending_goal

        self.goals = 0
        self.shots = 0
        self.completed_passes = 0
        self.failed_passes = 0
        self.possession_minutes = 0

    def place_formation(self, pitch):
        """Very basic 2-outfield-player formation, spread between own half
        and attacking third, on either side of the pitch depending on
        which goal the team defends. This is a placeholder for a real
        formation system once you scale to 11-a-side."""
        own_x = self.defending_goal[0]
        opp_x = self.attacking_goal[0]

        # one player sits deeper, one sits higher up the pitch
        deep_x = own_x + (opp_x - own_x) * 0.35
        high_x = own_x + (opp_x - own_x) * 0.65

        self.players[0].position = (deep_x, 24)
        self.players[1].position = (high_x, 44)

        self.goalkeeper.position = (own_x + (opp_x - own_x) * 0.03, pitch.center[1])


class Match:
    def __init__(self, home, away):
        self.pitch = Pitch()

        self.home = home
        self.away = away

        self.home.place_formation(self.pitch)
        self.away.place_formation(self.pitch)

        self.minute = 0
        self.home_goals = 0
        self.away_goals = 0

        self.possession = random.choice([home, away])
        self.ball_position = self.pitch.center

    def commentary(self, text):
        print(f"{self.minute:02d}' {text}")

    def switch_possession(self):
        self.possession = self.away if self.possession == self.home else self.home

    def opponent_of(self, team):
        return self.away if team == self.home else self.home

    def random_outfield_player(self, team):
        return random.choice(team.players)

    def closest_to_ball(self, team):
        return min(team.players, key=lambda p: distance(p.position, self.ball_position))

    def move_player(self, player, target, fraction):
        """Move player a fraction of the way toward target, tracking
        distance covered (useful once this feeds a pygame renderer)."""
        new_x = player.position[0] + (target[0] - player.position[0]) * fraction
        new_y = player.position[1] + (target[1] - player.position[1]) * fraction

        player.distance_covered += distance(player.position, (new_x, new_y))
        player.position = (new_x, new_y)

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

        # longer passes are harder: lose up to ~30 rating points over
        # the length of the pitch
        distance_penalty = (pass_distance / self.pitch.length) * 30
        success_chance = (passer.passing - distance_penalty) / 100
        success = random.random() < max(success_chance, 0.05)

        if success:
            passer.completed_passes += 1
            team.completed_passes += 1
            self.ball_position = receiver.position
            self.commentary(
                f"{passer.name} plays a {pass_distance:.1f}m pass to {receiver.name}."
            )
        else:
            passer.failed_passes += 1
            team.failed_passes += 1
            interceptor = self.closest_to_ball(opponent)
            self.ball_position = interceptor.position
            self.commentary(
                f"{passer.name}'s {pass_distance:.1f}m pass is intercepted by {interceptor.name}."
            )
            self.switch_possession()

    def simulate_dribble(self):
        team = self.possession
        dribbler = self.closest_to_ball(team)

        success = random.random() < dribbler.dribbling / 100

        # advance toward the attacking goal, roughly proportional to
        # dribbling ability
        step = 3 + dribbler.dribbling / 100 * 5
        direction = 1 if team.attacking_goal[0] > dribbler.position[0] else -1
        target = (dribbler.position[0] + direction * step, dribbler.position[1])
        target = (max(0, min(self.pitch.length, target[0])), dribbler.position[1])

        if success:
            self.move_player(dribbler, target, 1.0)
            self.ball_position = dribbler.position
            self.commentary(f"{dribbler.name} beats his marker and drives forward.")
        else:
            self.commentary(f"{dribbler.name} loses possession.")
            defender = self.closest_to_ball(self.opponent_of(team))
            self.ball_position = defender.position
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

        # distance makes both scoring and saving harder to convert;
        # normalize against the pitch's defined shooting range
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
        else:
            self.commentary(f"{keeper.name} makes the save.")
            self.ball_position = keeper.position

    def choose_event(self, team):
        shooter = self.closest_to_ball(team)
        shot_distance = distance(shooter.position, team.attacking_goal)

        weights = {"pass": 60, "dribble": 30, "shot": 10}

        # only realistically shoot from within shooting range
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
            self.minute = minute

            self.possession.possession_minutes += 1

            if minute == 45:
                print("\n========== HALF TIME ==========")
                print(
                    f"Score: {self.home.name} {self.home_goals}-{self.away_goals} {self.away.name}"
                )
                print("================================\n")

            event = self.choose_event(self.possession)

            if event == "pass":
                self.simulate_pass()
            elif event == "dribble":
                self.simulate_dribble()
            else:
                self.simulate_shot()

        print("\n========== FULL TIME ==========")
        print(
            f"{self.home.name} {self.home_goals}-{self.away_goals} {self.away.name}"
        )
        print("===============================\n")

        self.print_stats()

    def print_stats(self):
        total_possession = (
            self.home.possession_minutes + self.away.possession_minutes
        )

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
        for p in self.home.players + self.away.players:
            print(f"{p.name:<15}: {p.distance_covered:.0f}")
        print()

        print("Goalscorers")
        for p in self.home.players + self.away.players:
            if p.goals:
                print(f"{p.name}: {p.goals}")


pitch = Pitch()

home_players = [
    Player("Messi", 95, 94, 97),
    Player("Pedri", 78, 91, 88),
]

away_players = [
    Player("Mbappe", 94, 84, 94),
    Player("Bellingham", 82, 88, 86),
]

home_keeper = Player("Ter Stegen", 0, 0, 0, goalkeeping=92)
away_keeper = Player("Courtois", 0, 0, 0, goalkeeping=94)

home = Team(
    "Barcelona", home_players, home_keeper,
    attacking_goal=pitch.away_goal, defending_goal=pitch.home_goal,
)
away = Team(
    "Madrid", away_players, away_keeper,
    attacking_goal=pitch.home_goal, defending_goal=pitch.away_goal,
)

match = Match(home, away)
match.play()