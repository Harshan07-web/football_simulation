
import random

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

class Player:
    def __init__(self, name, shooting, passing, dribbling, goalkeeping=0):
        self.pitch = Pitch()
        self.name = name
        self.shooting = shooting
        self.passing = passing
        self.dribbling = dribbling
        self.goalkeeping = goalkeeping

        self.goals = 0
        self.assists = 0
        self.shots = 0
        self.completed_passes = 0
        self.failed_passes = 0


class Team:
    def __init__(self, name, players, goalkeeper):
        self.name = name
        self.players = players
        self.goalkeeper = goalkeeper

        self.goals = 0
        self.shots = 0
        self.completed_passes = 0
        self.failed_passes = 0
        self.possession_minutes = 0


class Match:
    def __init__(self, home, away):
        self.home = home
        self.away = away

        self.minute = 0
        self.home_goals = 0
        self.away_goals = 0

        self.possession = random.choice([home, away])

    def commentary(self, text):
        print(f"{self.minute:02d}' {text}")

    def switch_possession(self):
        self.possession = self.away if self.possession == self.home else self.home

    def random_outfield_player(self, team):
        return random.choice(team.players)

    def simulate_pass(self):
        team = self.possession
        opponent = self.away if team == self.home else self.home

        passer = self.random_outfield_player(team)
        receiver = self.random_outfield_player(team)

        while receiver == passer:
            receiver = self.random_outfield_player(team)

        success = random.random() < passer.passing / 100

        if success:
            passer.completed_passes += 1
            team.completed_passes += 1
            self.commentary(f"{passer.name} passes to {receiver.name}.")
        else:
            passer.failed_passes += 1
            team.failed_passes += 1
            self.commentary(
                f"{passer.name}'s pass is intercepted by {opponent.name}."
            )
            self.switch_possession()

    def simulate_dribble(self):
        team = self.possession
        dribbler = self.random_outfield_player(team)

        success = random.random() < dribbler.dribbling / 100

        if success:
            self.commentary(f"{dribbler.name} beats his marker.")
        else:
            self.commentary(f"{dribbler.name} loses possession.")
            self.switch_possession()

    def simulate_shot(self):
        attacking = self.possession
        defending = self.away if attacking == self.home else self.home

        shooter = self.random_outfield_player(attacking)
        keeper = defending.goalkeeper

        shooter.shots += 1
        attacking.shots += 1

        self.commentary(f"{shooter.name} shoots!")

        shot_score = shooter.shooting + random.randint(-10, 10)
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

            self.switch_possession()
        else:
            self.commentary(f"{keeper.name} makes the save.")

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

            event = random.choices(
                ["pass", "dribble", "shot"],
                weights=[60, 30, 10],
                k=1,
            )[0]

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

        print(f"Shots")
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

        print("Goalscorers")
        for p in self.home.players + self.away.players:
            if p.goals:
                print(f"{p.name}: {p.goals}")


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

home = Team("Barcelona", home_players, home_keeper)
away = Team("Madrid", away_players, away_keeper)

match = Match(home, away)
match.play()
