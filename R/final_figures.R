# Final-report figures in R (ggplot2), drawn from the CSV files the notebook writes to outputs/.
# Run from the project folder after the notebook:   Rscript R/final_figures.R
# Packages: ggplot2, dplyr, tidyr, readr, scales  (install.packages(c("ggplot2", "dplyr", "tidyr", "readr", "scales")))

suppressPackageStartupMessages({
  library(ggplot2); library(dplyr); library(tidyr); library(readr); library(scales)
})

out_dir <- "outputs"
tab <- function(name) read_csv(file.path(out_dir, "tables", paste0(name, ".csv")), show_col_types = FALSE)
fig_dir <- file.path(out_dir, "figures_R")
dir.create(fig_dir, showWarnings = FALSE, recursive = TRUE)

# One look for every chart, matching the notebook's colours
ink <- "#0b0b0b"; ink2 <- "#52514e"; muted <- "#8a8984"; grid_col <- "#e4e3df"; surface <- "#fcfcfb"
blue <- "#2a78d6"; orange <- "#eb6834"; green <- "#1baf7a"; grey <- "#b5b4ae"; navy <- "#13233F"
theme_epl <- theme_minimal(base_size = 11) +
  theme(plot.background = element_rect(fill = surface, colour = NA),
        panel.grid.major = element_line(colour = grid_col, linewidth = 0.4),
        panel.grid.minor = element_blank(),
        plot.title = element_text(face = "bold", colour = ink, size = 12),
        plot.subtitle = element_text(colour = ink2, size = 9.5),
        axis.text = element_text(colour = ink2), axis.title = element_text(colour = ink2, size = 9.5),
        legend.position = "bottom", legend.title = element_blank(), legend.text = element_text(colour = ink2))
save <- function(p, name, w = 8, h = 4.5) {
  ggsave(file.path(fig_dir, paste0(name, ".png")), p, width = w, height = h, dpi = 200, bg = surface)
  cat("wrote", name, "\n")
}
# Smaller copies with larger relative text, for slides
slide_dir <- file.path(fig_dir, "slides")
dir.create(slide_dir, showWarnings = FALSE)
theme_slide <- theme(text = element_text(size = 10.5), plot.title = element_text(size = 11.5, face = "bold"),
                     plot.subtitle = element_text(size = 9), axis.text = element_text(size = 9),
                     axis.title = element_text(size = 9.5), legend.text = element_text(size = 9))
save_slide <- function(p, name, w, h) {
  ggsave(file.path(slide_dir, paste0(name, ".png")), p + theme_slide, width = w, height = h, dpi = 250, bg = "#F9F9F9")
}

# 1. Experiment 1: six test seasons, every model against the baselines --------------------------------------
e1 <- tab("exp1_rolling_by_season")
e1_mean <- e1 %>% group_by(model) %>% summarise(log_loss = mean(log_loss), sd = sd(log_loss), .groups = "drop") %>%
  mutate(kind = case_when(model == "Bookmaker odds" ~ "Bookmakers",
                          model %in% c("Elo only (LogReg)", "Class frequency") ~ "Baseline", TRUE ~ "Our models"))
p1 <- ggplot(e1_mean, aes(x = log_loss, y = reorder(model, -log_loss), fill = kind)) +
  geom_col(width = 0.6) +
  geom_text(aes(label = sprintf("%.4f", log_loss)), hjust = -0.15, size = 3.2, colour = ink2) +
  scale_fill_manual(values = c("Our models" = blue, "Baseline" = grey, "Bookmakers" = navy)) +
  coord_cartesian(xlim = c(min(e1_mean$log_loss) - 0.02, max(e1_mean$log_loss) + 0.02)) +
  labs(title = "Experiment 1: mean log loss over six test seasons", x = "log loss (lower is better)", y = NULL,
       subtitle = sprintf("%s to %s, %s matches", min(e1$`test season`), max(e1$`test season`),
                          format(380 * length(unique(e1$`test season`)), big.mark = ","))) +
  theme_epl
save(p1, "r01_exp1_six_seasons")

# 2. Experiment 6: does xG / FPL data help, season by season? ------------------------------------------------
e6 <- tab("exp6_by_season")
keep <- c("LogReg, 36 features", "LogReg, + xG", "LogReg, + FPL", "LogReg, + xG + FPL", "LogReg, + xG + squad-value ratio", "Bookmaker odds")
p2 <- e6 %>% filter(model %in% keep) %>%
  mutate(model = factor(model, levels = keep)) %>%
  ggplot(aes(x = `test season`, y = log_loss, colour = model, group = model)) +
  geom_line(linewidth = 0.9) + geom_point(size = 2) +
  scale_colour_manual(values = c(grey, blue, green, "#eda100", orange, navy)) +
  labs(title = "Experiment 6: adding xG and FPL features, each test season",
       subtitle = "Logistic regression, all trained from 2016-17; lower is better",
       x = NULL, y = "log loss") +
  theme_epl + guides(colour = guide_legend(nrow = 2))
save(p2, "r02_exp6_by_season")
save_slide(p2, "r02_exp6_by_season", 4.6, 2.9)

# 3. xG explains goals: team-season xG difference vs goal difference ---------------------------------------
xg <- read_csv(file.path(out_dir, "xg_matches.csv"), show_col_types = FALSE)
team_season <- bind_rows(
  xg %>% transmute(Season, team = HomeTeam, gf = FTHG, ga = FTAG, xgf = HxG, xga = AxG),
  xg %>% transmute(Season, team = AwayTeam, gf = FTAG, ga = FTHG, xgf = AxG, xga = HxG)) %>%
  group_by(Season, team) %>%
  summarise(games = n(), gd = sum(gf - ga) / games, xgd = sum(xgf - xga) / games, .groups = "drop") %>%
  filter(games >= 30)
r_xg <- cor(team_season$gd, team_season$xgd)
p3 <- ggplot(team_season, aes(x = xgd, y = gd)) +
  geom_abline(slope = 1, intercept = 0, colour = muted, linetype = "dashed") +
  geom_point(colour = blue, alpha = 0.6, size = 1.8) +
  geom_smooth(method = "lm", formula = y ~ x, se = FALSE, colour = orange, linewidth = 0.9) +
  labs(title = "xG difference tracks goal difference",
       subtitle = sprintf("One point per team and season (%d team-seasons), correlation %.2f", nrow(team_season), r_xg),
       x = "xG difference per match", y = "goal difference per match") +
  theme_epl
save(p3, "r03_xg_vs_goal_difference", w = 6.5, h = 4.8)
save_slide(p3, "r03_xg_vs_goal_difference", 4.2, 3.2)

# 4. The current season: models trained before it started ---------------------------------------------------
live_path <- file.path(out_dir, "tables", "exp4_live_by_round.csv")
if (file.exists(live_path)) {
  lv <- read_csv(live_path, show_col_types = FALSE) %>%
    select(round, starts_with("cumulative")) %>%
    pivot_longer(-round, names_to = "model", values_to = "log_loss") %>%
    mutate(model = recode(model, "cumulative model" = "Final model", "cumulative midpoint" = "Midpoint model",
                          "cumulative elo_only" = "Elo only"))
  p4 <- ggplot(lv, aes(x = round, y = log_loss, colour = model)) +
    geom_line(linewidth = 0.9) + geom_point(size = 2) +
    scale_colour_manual(values = c("Final model" = orange, "Midpoint model" = blue, "Elo only" = grey)) +
    scale_x_continuous(breaks = unique(lv$round)) +
    labs(title = "Current season so far: cumulative log loss by gameweek",
         subtitle = "Every model was trained before the season started", x = "gameweek", y = "log loss so far") +
    theme_epl
  save(p4, "r04_live_season")
  save_slide(p4 + labs(title = "2026-27 so far: cumulative log loss"), "r04_live_season", 4.3, 2.35)
}

# 5. Draws: how often matches end level, by predicted draw chance -----------------------------------------
dc <- tab("exp5_draw_calibration")
avg_draw <- weighted.mean(dc$draw_rate, dc$matches) # each forecaster covers the same matches
p5 <- ggplot(dc, aes(x = q, y = draw_rate, colour = forecaster, group = forecaster)) +
  geom_hline(yintercept = avg_draw / 1, colour = muted, linetype = "dashed") +
  geom_line(linewidth = 0.9) + geom_point(size = 2) +
  scale_colour_manual(values = c("3-class LogReg P(D)" = blue, "Draw model" = orange, "Bookmakers P(D)" = navy),
                      labels = c("3-class LogReg P(D)" = "Our 3-outcome model", "Draw model" = "Draw-only model",
                                 "Bookmakers P(D)" = "Bookmakers")) +
  scale_y_continuous(labels = percent_format(accuracy = 1)) +
  labs(title = "Draws are hard to predict for everyone",
       subtitle = "Six test seasons split into fifths by predicted P(draw); dashed line = average draw rate",
       x = "fifth of matches (Q1 = least likely to draw)", y = "share that ended in a draw") +
  theme_epl
save(p5, "r05_draw_fifths")
save_slide(p5, "r05_draw_fifths", 4.6, 2.9)

# 6. Elo ratings over time for the clubs with the most titles in the data -----------------------------------
elo <- read_csv(file.path(out_dir, "team_elo_history.csv"), show_col_types = FALSE)
clubs <- c("Man City", "Liverpool", "Arsenal", "Chelsea", "Man United", "Tottenham")
p6 <- elo %>% filter(team %in% clubs) %>%
  ggplot(aes(x = Date, y = elo, colour = team)) +
  geom_line(linewidth = 0.5, alpha = 0.9) +
  scale_colour_manual(values = c(blue, orange, green, "#eda100", "#e87ba4", navy)) +
  labs(title = "Elo ratings before every match, 2000-01 to today", x = NULL, y = "Elo rating") +
  theme_epl + guides(colour = guide_legend(nrow = 1))
save(p6, "r06_elo_history", w = 9, h = 4.5)

# 7. Which feature groups the final model relies on ---------------------------------------------------------
gi <- tab("exp6_group_importance")
names(gi)[names(gi) == "log loss rise when shuffled"] <- "rise"
p7 <- ggplot(gi, aes(x = rise, y = reorder(group, rise), fill = group %in% c("xG", "FPL"))) +
  geom_col(width = 0.55) +
  geom_errorbarh(aes(xmin = rise - sd, xmax = rise + sd), height = 0.2, colour = ink2) +
  geom_vline(xintercept = 0, colour = ink2) +
  scale_fill_manual(values = c(`TRUE` = orange, `FALSE` = blue), labels = c(`TRUE` = "new data", `FALSE` = "midpoint features")) +
  labs(title = "Which feature groups the final model relies on",
       subtitle = "Rise in validation log loss when a whole group is shuffled", x = "log loss rise", y = NULL) +
  theme_epl
save(p7, "r07_group_importance", w = 7, h = 4)
save_slide(p7, "r07_group_importance", 4.7, 2.75)

# 8. Experiment 7: other rating systems against Elo, each test season ---------------------------------------
e7_path <- file.path(out_dir, "tables", "exp7_by_season.csv")
if (file.exists(e7_path)) {
  sys7 <- c("pi-rating", "pi-rating on xG", "Glicko-2", "TrueSkill", "OpenSkill")
  d7 <- read_csv(e7_path, show_col_types = FALSE) %>%
    filter(model %in% c("Elo", sys7)) %>%
    select(model, `test season`, log_loss) %>%
    pivot_wider(names_from = model, values_from = log_loss) %>%
    pivot_longer(all_of(sys7), names_to = "system", values_to = "ll") %>%
    mutate(diff = 1000 * (ll - Elo), system = factor(system, levels = sys7))
  p8 <- ggplot(d7, aes(x = `test season`, y = diff, colour = system, group = system)) +
    geom_hline(yintercept = 0, colour = ink2) +
    geom_line(linewidth = 0.9) + geom_point(size = 2) +
    scale_colour_manual(values = c(orange, "#eda100", green, "#6250d6", "#e87ba4")) +
    labs(title = "Experiment 7: other rating systems against Elo",
         subtitle = "Rating features alone, each test season; below 0 = better than Elo",
         x = NULL, y = "log loss minus Elo's (x 1000)") +
    theme_epl + guides(colour = guide_legend(nrow = 2))
  save(p8, "r08_exp7_rating_systems")
  save_slide(p8, "r08_exp7_rating_systems", 4.6, 2.9)
}

cat("All R figures are in", fig_dir, "\n")
