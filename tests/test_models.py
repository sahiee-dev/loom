from loom.models import Plan, SubTask, TaskStatus


def test_ready_tasks_respects_dependencies():
    a = SubTask(id="a", description="first")
    b = SubTask(id="b", description="second", depends_on=["a"])
    plan = Plan(goal="g", subtasks=[a, b])

    ready = plan.ready_tasks()
    assert [t.id for t in ready] == ["a"]

    a.status = TaskStatus.PASSED
    ready = plan.ready_tasks()
    assert [t.id for t in ready] == ["b"]


def test_is_complete():
    a = SubTask(id="a", description="first", status=TaskStatus.PASSED)
    b = SubTask(id="b", description="second", status=TaskStatus.ABANDONED)
    plan = Plan(goal="g", subtasks=[a, b])
    assert plan.is_complete()

    c = SubTask(id="c", description="third", status=TaskStatus.PENDING)
    plan2 = Plan(goal="g", subtasks=[a, c])
    assert not plan2.is_complete()


def test_ready_tasks_excludes_in_progress_and_done():
    a = SubTask(id="a", description="x", status=TaskStatus.IN_PROGRESS)
    b = SubTask(id="b", description="y", status=TaskStatus.PASSED)
    plan = Plan(goal="g", subtasks=[a, b])
    assert plan.ready_tasks() == []
