use super::*;

impl Studio {
    pub(super) fn rows(&self) -> Vec<Row> {
        match self.page {
            Page::Home => self.library_rows(false),
            Page::Import => self.library_rows(true),
            Page::Course => self.course_rows(),
            Page::CourseActions => self.course_actions(),
            Page::Editor => self.editor_rows(),
            Page::Objective => self.objective_rows(),
            Page::Training => self.training_rows(),
            Page::TrainingMode => self.mode_rows(None),
            Page::RewardSettings => self.reward_settings_rows(),
            Page::RewardValue(key) => self.reward_value_rows(key),
            Page::EnvironmentVersions => self.environment_rows(),
            Page::Version(component) => self.version_choices(component),
            Page::Combinations(version) => self.mode_rows(Some(version)),
            Page::TrainingConfig => self.archived_config_rows(),
            Page::Evaluate => self.evaluate_rows(),
            Page::TrainingCourse if self.entries.is_empty() => {
                vec![Row::label("No courses found.")]
            }
            Page::TrainingCourse => self
                .entries
                .iter()
                .map(|entry| {
                    Row::entry(
                        course_name(entry),
                        entry.source.label(),
                        Action::ChooseTrainingCourse(entry.clone()),
                    )
                })
                .collect(),
            Page::Replays => self.replay_rows(),
            Page::Run => self.run_rows(),
            Page::Save => vec![
                Row::heading("Course name"),
                Row::field(format!("{}_", self.name)),
                Row::label("Lowercase a-z, 0-9, - or _."),
            ],
            Page::Confirm => self
                .confirm
                .as_ref()
                .map_or_else(Vec::new, |(label, request)| {
                    let mut rows = Vec::new();
                    if let Request::Load(entry, _, _) = request
                        && let Some((min, max)) = self
                            .detail
                            .as_ref()
                            .and_then(|detail| detail.destination.as_ref().ok())
                            .and_then(|draft| draft.pos1.zip(draft.pos2))
                    {
                        rows.push(Row::heading(course_name(entry)));
                        rows.push(Row::label(format!(
                            "{}  to  {}",
                            cell_label(min),
                            cell_label(max)
                        )));
                    }
                    if let Request::Start(entry, digest, profile, seconds, overrides) = request {
                        rows.extend(
                            self.start_config_rows(entry, digest, *profile, *seconds, overrides),
                        );
                    } else {
                        rows.push(Row::label(label));
                    }
                    rows
                }),
            Page::Settings => vec![
                Row::heading("In the world"),
                Row::button(
                    if self.hide_guidance {
                        "Editor guidance: off"
                    } else {
                        "Editor guidance: on"
                    },
                    Action::ToggleGuidance,
                ),
                Row::button(
                    if self.hide_markers {
                        "Course markers: off"
                    } else {
                        "Course markers: on"
                    },
                    Action::ToggleMarkers,
                ),
                Row::heading("Minecraft options"),
                Row::label("Shortcut: Options > Mods"),
                Row::label("Superflat: Void Parkour World, Sandstone Workshop"),
            ],
        }
    }

    pub(super) fn primary(&self) -> Option<Control> {
        let control = match self.page {
            Page::Home if self.draft.start_cell().is_some() => {
                self.creative_control("Open editor", Action::Page(Page::Editor))
            }
            Page::Home => self.creative_control("New course", Action::Page(Page::Editor)),
            Page::Import => Control::new("Check for files", Action::Request(Request::Library)),
            Page::Course => {
                let detail = self.detail.as_ref()?;
                if detail.offset == [0; 3]
                    && self.loaded.as_ref() == Some(&detail.entry)
                    && detail.destination.as_ref().is_ok_and(|draft| {
                        self.draft.start_cell() == draft.start_cell()
                            && self.draft.goal == draft.goal
                    })
                {
                    self.creative_control("Open editor", Action::Page(Page::Editor))
                } else {
                    let label = if detail.offset != [0; 3] {
                        if self.draft.dirty {
                            "Save a new placed copy and replace the unsaved draft?"
                        } else {
                            "Place the course here and save a new copy in My Courses?"
                        }
                    } else if self.draft.dirty {
                        "Place the missing blocks and replace the unsaved draft?"
                    } else {
                        "Place missing course blocks here? Conflicting blocks will prevent placement."
                    };
                    if detail.destination.is_ok() {
                        self.creative_control(
                            "Load into world",
                            Action::Confirm(
                                label.into(),
                                Request::Load(
                                    detail.entry.clone(),
                                    detail.digest.clone(),
                                    detail.offset,
                                ),
                            ),
                        )
                    } else {
                        Control::disabled("Load into world")
                    }
                }
            }
            Page::Editor => return self.editor_primary(),
            Page::Training => return self.training_primary(),
            Page::RewardSettings => {
                if self
                    .selected_reward_overrides()
                    .is_some_and(|values| !values.is_empty())
                {
                    Control::new("Reset defaults", Action::ResetRewards)
                } else {
                    Control::disabled("Reset defaults")
                }
            }
            Page::RewardValue(key) => {
                if self.edited_reward_value().is_some() {
                    Control::new("Apply value", Action::ApplyReward(key))
                } else {
                    Control::disabled("Apply value")
                }
            }
            Page::Replays => return self.replay_primary(),
            Page::Run => return self.run_primary(),
            Page::Save if self.name.is_empty() || self.saving => Control::disabled("Save course"),
            Page::Save => Control::new(
                if self.copy.as_ref().is_some_and(|(_, export)| *export) {
                    "Export file"
                } else {
                    "Save course"
                },
                Action::Save,
            ),
            Page::Confirm => {
                let (_, request) = self.confirm.as_ref()?;
                if self.busy() {
                    Control::disabled(request.confirmation().1)
                } else {
                    Control::new(request.confirmation().1, Action::Request(request.clone()))
                }
            }
            _ => return None,
        };
        Some(control)
    }

    fn creative_control(&self, label: &str, action: Action) -> Control {
        if self.creative {
            Control::new(label, action)
        } else {
            Control::disabled(label)
        }
    }

    fn library_rows(&self, imports_only: bool) -> Vec<Row> {
        let mut rows = Vec::new();
        if imports_only {
            rows.push(Row::label(
                "Place .json files in artifacts/courses/_imports.",
            ));
        } else {
            if self.owner.is_none() {
                rows.push(Row::label("Open a local Creative or Spectator world."));
            } else if self.entries.is_empty() {
                rows.push(Row::label(if self.busy() || self.load_library_on_open {
                    "Loading courses…"
                } else {
                    "No courses found."
                }));
                rows.push(Row::button(
                    "Refresh library",
                    Action::Request(Request::Library),
                ));
            }
            rows.extend(self.active_run_section(false));
        }
        for (source, label) in [
            (Source::BuiltIn, "Built-in courses"),
            (Source::Owned, "Saved in this world"),
            (Source::Import, "Imported courses"),
        ] {
            if imports_only && source != Source::Import {
                continue;
            }
            let mut entries = self
                .entries
                .iter()
                .filter(|entry| entry.source == source)
                .peekable();
            if entries.peek().is_none() {
                if imports_only {
                    rows.push(Row::heading(label));
                    rows.push(Row::label("None found."));
                }
                continue;
            }
            rows.push(Row::heading(label));
            rows.extend(entries.map(|entry| {
                let meta = if self.loaded.as_ref() == Some(entry) {
                    "Loaded in this session"
                } else {
                    match (entry.source, entry.name.as_str()) {
                        (Source::BuiltIn, "six-jump") => "Original course · Six jumps",
                        (Source::BuiltIn, "ceiling-two-jump") => "Low ceiling · Two jumps",
                        _ => entry.source.label(),
                    }
                };
                Row::entry(course_name(entry), meta, Action::Course(entry.clone()))
            }));
            if source == Source::BuiltIn && !imports_only {
                rows.push(Row::pair(
                    Control::new("All replays", Action::Page(Page::Replays)),
                    self.creative_control("Training in this save", Action::WorldTraining),
                ));
            }
        }
        if !imports_only
            && !self
                .entries
                .iter()
                .any(|entry| entry.source == Source::BuiltIn)
        {
            rows.push(Row::button("All replays", Action::Page(Page::Replays)));
        }
        rows
    }

    fn course_rows(&self) -> Vec<Row> {
        let Some(detail) = &self.detail else {
            return vec![Row::label(if self.busy() {
                "Loading course…"
            } else {
                "Could not open course."
            })];
        };
        let entry = &detail.entry;
        let course = &detail.course;
        let relocated = detail.offset != [0; 3];
        let placement = |label, target| {
            self.creative_control(
                label,
                Action::Request(Request::ChoosePlacement(
                    entry.clone(),
                    detail.digest.clone(),
                    target,
                )),
            )
        };
        let count = course.route.as_ref().map_or(0, |route| route.targets.len());
        let goal = crate::parkour_library::cell(course.goal.min);
        let [sx, sy, sz] = course.spawn.position;
        let mut rows = vec![
            Row::label(format!(
                "{}  /  {} blocks  /  {} objectives",
                entry.source.label(),
                course.blocks.len(),
                count
            )),
            Row::heading(if relocated {
                "New placement"
            } else {
                "Original placement"
            }),
            Row::pair(
                placement("At my position", PlacementTarget::Player),
                placement("Random free spot", PlacementTarget::Random),
            ),
        ];
        if relocated {
            rows.push(Row::button(
                "Use original position",
                Action::Request(Request::Inspect(entry.clone())),
            ));
        }
        match &detail.destination {
            Ok(draft) => {
                if let Some((min, max)) = draft.pos1.zip(draft.pos2) {
                    rows.push(Row::label(format!(
                        "{}  to  {}",
                        cell_label(min),
                        cell_label(max)
                    )));
                }
                rows.push(Row::pair(
                    Control::new("Preview placement", Action::WorldPreview),
                    Control::new("View replays", Action::BrowseCourseReplays),
                ));
            }
            Err(reason) => {
                rows.push(Row::label(reason));
                rows.push(Row::button("View replays", Action::BrowseCourseReplays));
            }
        }
        rows.push(Row::pair(
            if relocated {
                Control::disabled("Train AI")
            } else {
                self.creative_control("Train AI", Action::TrainCourse)
            },
            if relocated || count == 0 {
                Control::disabled("Evaluate AI")
            } else {
                Control::new("Evaluate AI", Action::EvaluateCourse)
            },
        ));
        rows.push(Row::button(
            "Manage course",
            Action::Page(Page::CourseActions),
        ));
        if relocated {
            rows.push(Row::label(
                "Load the placed copy before training or evaluating.",
            ));
        } else if count == 0 {
            rows.push(Row::label(
                "Add intermediate route targets to evaluate a policy.",
            ));
        } else if !self.creative {
            rows.push(Row::label("Creative mode required to edit or train."));
        }
        rows.push(Row::heading("Route markers"));
        rows.push(Row::label(format!(
            "Start  ({sx:.1}, {sy:.1}, {sz:.1})   /   Finish  {}",
            cell_label(goal)
        )));
        rows
    }

    fn evaluate_rows(&self) -> Vec<Row> {
        let Some(detail) = &self.detail else {
            return vec![Row::label("Select a course first.")];
        };
        let mode_label = match self.eval_mode {
            0 => "Mode: Sample (16 attempts)",
            1 => "Mode: Sample (64 attempts)",
            2 => "Mode: Sample (256 attempts)",
            3 => "Mode: Sample (512 attempts)",
            _ => "Mode: Greedy (1 attempt)",
        };
        let mut rows = vec![
            Row::heading(course_name(&detail.entry)),
            Row::pair(
                Control::new(mode_label, Action::CycleEvalMode),
                Control::new("Refresh list", Action::Request(Request::ListModels)),
            ),
            Row::heading("Checkpoints"),
        ];
        if self.eval_models.is_empty() {
            rows.push(Row::label(if self.busy() {
                "Scanning artifacts/ for checkpoints…"
            } else {
                "No policy checkpoints found under artifacts/."
            }));
        } else {
            for model in &self.eval_models {
                rows.push(Row::entry(
                    model.label.clone(),
                    model.layout.clone(),
                    Action::EvaluateModel(model.id.clone()),
                ));
            }
        }
        rows
    }

    fn course_actions(&self) -> Vec<Row> {
        let Some(detail) = &self.detail else {
            return Vec::new();
        };
        let entry = &detail.entry;
        let mut rows = vec![
            Row::label(format!("{}  /  {}", entry.name, entry.source.label())),
            Row::controls(
                self.creative_control("Duplicate in this save", Action::Copy(entry.clone(), false)),
            ),
            Row::controls(
                self.creative_control("Export a file copy", Action::Copy(entry.clone(), true)),
            ),
        ];
        if entry.source == Source::Owned {
            rows.push(Row::controls(self.creative_control("Remove saved course", Action::Confirm(
                "Move the course file to a recoverable backup? Placed blocks will stay in the world.".into(),
                Request::Delete(entry.clone(), detail.digest.clone()),
            ))));
        }
        rows
    }

    fn objective_rows(&self) -> Vec<Row> {
        let i = self.objective;
        let Some(cell) = self.draft.route.get(i) else {
            return vec![Row::label("Objective removed.")];
        };
        let index = i.to_string();
        let move_control = |label, verb, enabled| {
            if enabled {
                Control::new(label, Action::Request(Request::author(&[verb, &index])))
            } else {
                Control::disabled(label)
            }
        };
        vec![
            Row::heading(format!("Objective {} of {}", i + 1, self.draft.route.len())),
            Row::label(cell_label(*cell)),
            Row::pair(
                move_control("Move earlier", "studio-up", i > 0),
                move_control("Move later", "studio-down", i + 1 < self.draft.route.len()),
            ),
            Row::button(
                "Remove objective",
                Action::Request(Request::author(&["studio-remove", &index])),
            ),
        ]
    }
}
