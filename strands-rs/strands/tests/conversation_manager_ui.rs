//! Compile errors of passing a conversation manager constructor's `Result` to the builder, checked
//! against the `.stderr` snapshots in `tests/ui_conversation_manager/`. Regenerate them with
//! `TRYBUILD=overwrite cargo test -p strands --test conversation_manager_ui` (the output does not depend on features).

#[test]
fn reports_a_manager_result_passed_without_question_mark() {
    trybuild::TestCases::new().compile_fail("tests/ui_conversation_manager/*.rs");
}
