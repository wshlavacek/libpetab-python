"""Tests for BNGL parameters defined by expressions of other parameters.

BNG computes the value of such a *derived parameter* again whenever one of
the parameters it refers to changes, so it is an algebraic entity in the
sense of the PEtab specification: no condition target and no parameter
table entry.
"""

import math
import shutil
import subprocess

import numpy as np
import pytest

from petab._models._entities import EntityDynamics
from petab.v2.models.bngl_model import BnglModel, _locate_bng2

from .test_lint_bngl_species import CONDITIONS, MODEL, PARAMETERS, lint

pytestmark = pytest.mark.skipif(
    _locate_bng2() is None, reason="BNG2.pl not available"
)

DERIVED_MODEL = MODEL.replace(
    "end parameters",
    "  kb 2*kp\n  k3 kb*2\n  Avo 6.022e23\n  ke exp(1)\n"
    # `e23` and `E4` are parameters, and exponents of numbers
    "  e23 1\n  E4 1\n  kn 2.5E4*1e+3*.5e-1\nend parameters",
).replace(
    "<-> A(b!1)@cyt.B(a!1)@cyt kp, ku", "<-> A(b!1)@cyt.B(a!1)@cyt kb, k3"
)

DECAY = """\
begin model
begin parameters
  k1 0.1
  k2 2*k1
end parameters
begin molecule types
  A()
end molecule types
begin seed species
  A() 100
end seed species
begin observables
  Molecules Atot A()
end observables
begin reaction rules
  A() -> 0 k2
end reaction rules
end model
generate_network({overwrite=>1})
"""


@pytest.mark.parametrize(
    "actions, expected",
    [
        # k1 changes at t = 1: k2 follows, from 0.2 to 2
        (
            (
                'simulate({method=>"ode",suffix=>"p1",t_end=>1,n_steps=>1})\n'
                'setParameter("k1",1)\n'
            ),
            100 * math.exp(-0.2) * math.exp(-2),
        ),
        # k2 is set: its value no longer depends on k1
        (
            (
                'setParameter("k2",0.5)\n'
                'simulate({method=>"ode",suffix=>"p1",t_end=>1,n_steps=>1})\n'
                'setParameter("k1",1)\n'
            ),
            100 * math.exp(-1.0),
        ),
    ],
    ids=["recomputed", "overridden"],
)
def test_bng_recomputes_derived_parameters(tmp_path, actions, expected):
    """The behavior of BNG2.pl that the classification rests on."""
    (tmp_path / "m.bngl").write_text(
        DECAY
        + actions
        + 'simulate({method=>"ode",suffix=>"p2",t_start=>1,t_end=>2,'
        "n_steps=>1,continue=>1})\n"
    )
    subprocess.run(  # noqa: S603
        [shutil.which("perl"), _locate_bng2(), "m.bngl"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    gdat = np.loadtxt(tmp_path / "m_p2.gdat", ndmin=2)
    assert gdat[-1, 0] == 2
    a_at_2 = gdat[-1, 1]
    assert a_at_2 == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize(
    "id_, dynamics",
    [
        ("kp", EntityDynamics.CONSTANT),
        # expressions of numbers only
        ("Avo", EntityDynamics.CONSTANT),
        ("ke", EntityDynamics.CONSTANT),
        ("kn", EntityDynamics.CONSTANT),
        # expressions of parameters, also of derived ones
        ("kb", EntityDynamics.ALGEBRAIC),
        ("k3", EntityDynamics.ALGEBRAIC),
    ],
)
def test_classification(id_, dynamics):
    model = BnglModel(DERIVED_MODEL, model_id="m")
    assert model._get_entity(id_).dynamics == dynamics


def eligibility_errors(issues) -> list[str]:
    return [
        i.message for i in issues if i.task == "CheckModelEntityEligibility"
    ]


@pytest.mark.parametrize("id_", ["kb", "k3"])
def test_derived_parameter_in_parameter_table(tmp_path, id_):
    errors = eligibility_errors(
        lint(
            tmp_path,
            model=DERIVED_MODEL,
            parameters_tsv=PARAMETERS + f"{id_}\ttrue\t0.01\t10\t\n",
        )
    )
    assert len(errors) == 1
    assert (
        f"`{id_}` (bngl:Parameter) cannot be listed in the parameter"
        in (errors[0])
    )


@pytest.mark.parametrize("id_", ["kb", "k3"])
def test_derived_parameter_as_condition_target(tmp_path, id_):
    errors = eligibility_errors(
        lint(
            tmp_path,
            model=DERIVED_MODEL,
            conditions_tsv=CONDITIONS + f"c_wash\t{id_}\t1\n",
        )
    )
    assert len(errors) == 1
    assert (
        f"`{id_}` (bngl:Parameter) cannot be a condition target" in (errors[0])
    )


def test_parameters_derived_ones_refer_to_remain_valid(tmp_path):
    """A condition may change kp after the start; BNG2.pl then computes kb
    and k3 again, as PEtab requires for algebraic entities."""
    issues = lint(
        tmp_path,
        model=DERIVED_MODEL,
        parameters_tsv=(
            "parameterId\testimate\tlowerBound\tupperBound\tnominalValue\n"
            "ku\ttrue\t0.01\t10\t\nAvo\tfalse\t\t\t6.022e23\n"
        ),
        conditions_tsv=CONDITIONS + "c_wash\tkp\t5\n",
    )
    assert not issues.has_errors(), issues
