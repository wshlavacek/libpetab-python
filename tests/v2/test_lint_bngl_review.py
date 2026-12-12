"""Review tests for :class:`petab.v2.lint.CheckBnglReferences` and for derived
BNGL parameters.

The oracle is BioNetGen 2.9.5 itself, not the code under test: species
names in the ``.net`` file of ``generate_network``, the ``type`` that
``writeXML`` gives each parameter (``Constant`` or ``ConstantExpression``),
and simulation results after ``setParameter``.

The tests that were written to show defects found in review now pass.
"""

import math
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from petab import v2
from petab._models._entities import EntityCategory, EntityDynamics
from petab.v2.models.bngl_model import BnglModel, _locate_bng2

from .test_lint_bngl_species import (
    CONDITIONS,
    EXPERIMENTS,
    MEASUREMENTS,
    MODEL,
    OBSERVABLES,
    PARAMETERS,
    SEED_A,
    SEED_B,
    lint,
    mapping,
)

pytestmark = pytest.mark.skipif(
    _locate_bng2() is None, reason="BNG2.pl not available"
)


def run_bng(directory: Path, name: str, text: str):
    """Write ``text`` to ``directory / name`` and run BNG2.pl on it."""
    (directory / name).write_text(text)
    return subprocess.run(  # noqa: S603
        [shutil.which("perl"), _locate_bng2(), name],
        cwd=directory,
        capture_output=True,
        text=True,
        check=False,
    )


def net_species(net_file: Path) -> list[tuple[str, str]]:
    """``(name, initial amount)`` of the species in a ``.net`` file."""
    block = net_file.read_text().split("begin species")[1]
    block = block.split("end species")[0]
    return [
        (line.split()[1], line.split()[2])
        for line in block.strip().splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def task_errors(issues, task: str) -> list[str]:
    return [i.message for i in issues if i.task == task]


def lint_models(tmp_path: Path, models: dict[str, str], **tables: str):
    """Like ``lint``, for a problem with several BNGL models."""
    for name, text in tables.items():
        (tmp_path / name.replace("_", ".", 1)).write_text(text)
    for model_id, text in models.items():
        (tmp_path / f"{model_id}.bngl").write_text(text)
    (tmp_path / "problem.yaml").write_text(
        "format_version: 2.0.0\n"
        "parameter_files: [parameters.tsv]\n"
        "observable_files: [observables.tsv]\n"
        "measurement_files: [measurements.tsv]\n"
        "condition_files: [conditions.tsv]\n"
        "experiment_files: [experiments.tsv]\n"
        "mapping_files: [mapping.tsv]\n"
        "model_files:\n"
        + "".join(
            f"  {model_id}:\n    location: {model_id}.bngl\n"
            "    language: bngl\n"
            for model_id in models
        )
    )
    return v2.Problem.from_yaml(tmp_path / "problem.yaml").validate()


# --- derived parameters --------------------------------------------------

#: Parameter names that are also exponent spellings or constant names,
#: redefinitions, and a parameter that refers to a derived one.
TRICKY_PARAMETERS = """\
begin model
begin parameters
  inf 1
  nan 2
  e 3
  E 4
  e3 5
  pi 6
  a 2
  k 1
  k 2*a
  r 5
  r2 3*r
  r 7
  t1 2*inf
  t2 nan+1
  t3 1.e3
  t4 2*e
  t5 3E+2*E
  t6 _e()*2
  t7 pi*2
  t8 if(1>0,e,2)
  t9 exp(1)*1.5e-3
  t10 1e3*e3
  t11 min(a,3)
  t12 -a
  t13 t1
  t14 2^3
end parameters
begin molecule types
  A()
end molecule types
begin seed species
  A() 1
end seed species
end model
"""


def test_derived_parameters_are_bngs_constant_expressions(tmp_path):
    """The parameters classified as algebraic are exactly those that BNG
    types ``ConstantExpression`` (an expression with parameter
    references) in its XML, and the others are BNG's ``Constant``."""
    (tmp_path / "model.bngl").write_text(TRICKY_PARAMETERS)
    result = run_bng(
        tmp_path,
        "read.bngl",
        'readFile({file=>"model.bngl",skip_actions=>1})\n'
        "writeXML({evaluate_expressions=>0})\n",
    )
    assert result.returncode == 0, result.stdout
    bng_types = {
        p.get("id"): p.get("type")
        for p in ET.parse(tmp_path / "read.xml").iter()  # noqa: S314
        if p.tag.endswith("}Parameter")
    }
    assert sorted(set(bng_types.values())) == [
        "Constant",
        "ConstantExpression",
    ]

    model = BnglModel(TRICKY_PARAMETERS, model_id="m")
    classified = {id_: model._get_entity(id_).dynamics for id_ in bng_types}
    expected = {
        id_: EntityDynamics.ALGEBRAIC
        if type_ == "ConstantExpression"
        else EntityDynamics.CONSTANT
        for id_, type_ in bng_types.items()
    }
    assert classified == expected


def test_bng_recomputes_a_chain_of_derived_parameters(tmp_path):
    """k3 refers to k2, which refers to k1. After setParameter("k1"), BNG
    computes k2 and then k3 again; both are classified as algebraic."""
    text = """\
begin model
begin parameters
  k1 0.1
  k2 2*k1
  k3 2*k2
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
  A() -> 0 k3
end reaction rules
end model
"""
    result = run_bng(
        tmp_path,
        "m.bngl",
        text + "generate_network({overwrite=>1})\n"
        'simulate({method=>"ode",suffix=>"p1",t_end=>1,n_steps=>1})\n'
        'setParameter("k1",1)\n'
        'simulate({method=>"ode",suffix=>"p2",t_start=>1,t_end=>2,'
        "n_steps=>1,continue=>1})\n",
    )
    assert result.returncode == 0, result.stdout
    a_at_2 = np.loadtxt(tmp_path / "m_p2.gdat", ndmin=2)[-1, 1]
    # k3 = 0.4 until t = 1, then 4
    assert a_at_2 == pytest.approx(100 * math.exp(-0.4 - 4), rel=1e-6)

    model = BnglModel(text, model_id="m")
    assert [model._get_entity(k).dynamics for k in ("k1", "k2", "k3")] == [
        EntityDynamics.CONSTANT,
        EntityDynamics.ALGEBRAIC,
        EntityDynamics.ALGEBRAIC,
    ]


def test_derived_parameter_cannot_be_reached_via_a_mapping_alias(tmp_path):
    """The algebraic classification is not bypassed through an alias:
    aliasing a parameter (a valid identifier) is refused on loading."""
    derived = MODEL.replace("end parameters", "  kb 2*kp\nend parameters")
    with pytest.raises(ValueError, match="Aliasing of entities"):
        lint(
            tmp_path,
            model=derived,
            mapping_tsv=mapping(B_free=SEED_B, kb_alias="kb"),
            conditions_tsv=CONDITIONS + "c_wash\tkb_alias\t1\n",
        )


#: MODEL with the size of `cyt` given by a parameter
VOLUME_MODEL = MODEL.replace("end parameters", "  vol 1\nend parameters")
VOLUME_MODEL = VOLUME_MODEL.replace("cyt 3 1", "cyt 3 2*vol")


def test_bng_recomputes_a_compartment_size_from_its_parameter(tmp_path):
    """BNG2.pl scales a bimolecular rate constant by the size of the
    compartment. After setParameter("vol"), the size ``2*vol`` is computed
    again. A compartment cannot be set directly."""
    text = """\
begin model
begin parameters
  vol 1
  k 0.1
end parameters
begin compartments
  cyt 3 2*vol
end compartments
begin molecule types
  A()
end molecule types
begin seed species
  A()@cyt 100
end seed species
begin observables
  Molecules Atot A()
end observables
begin reaction rules
  A()@cyt + A()@cyt -> 0 k
end reaction rules
end model
generate_network({overwrite=>1})
simulate({method=>"ode",suffix=>"p1",t_end=>1,n_steps=>1})
"""
    result = run_bng(
        tmp_path,
        "c.bngl",
        text + 'setParameter("vol",100)\n'
        'simulate({method=>"ode",suffix=>"p2",t_start=>1,t_end=>2,'
        "n_steps=>1,continue=>1})\n",
    )
    assert result.returncode == 0, result.stdout
    # dA/dt = -c A^2, so 1/A(t1) - 1/A(t0) = c (t1 - t0);
    # the continued simulation writes t = 2 only
    p1 = np.loadtxt(tmp_path / "c_p1.gdat", ndmin=2)
    p2 = np.loadtxt(tmp_path / "c_p2.gdat", ndmin=2)
    assert p1[:, 0].tolist() == [0, 1]
    assert p2[:, 0].tolist() == [2]
    a0, a1, a2 = p1[0, 1], p1[1, 1], p2[0, 1]
    c_before = 1 / a1 - 1 / a0
    c_after = 1 / a2 - 1 / a1
    assert c_before / c_after == pytest.approx(100, rel=1e-4)

    result = run_bng(
        tmp_path,
        "d.bngl",
        text + 'setParameter("cyt",100)\n',
    )
    assert result.returncode != 0
    assert "Parameter cyt not defined" in result.stderr


@pytest.mark.parametrize("model", [MODEL, VOLUME_MODEL])
def test_compartment_is_no_condition_target(tmp_path, model):
    """BNG2.pl cannot set the size of a compartment, whether it is given
    by a number (MODEL) or by a parameter (VOLUME_MODEL)."""
    errors = task_errors(
        lint(
            tmp_path,
            model=model,
            conditions_tsv=CONDITIONS + "c_wash\tcyt\t5\n",
        ),
        "CheckBnglReferences",
    )
    assert len(errors) == 1
    assert "compartment `cyt`" in errors[0]


def test_parameter_of_a_compartment_size_remains_a_condition_target(
    tmp_path,
):
    issues = lint(
        tmp_path,
        model=VOLUME_MODEL,
        conditions_tsv=CONDITIONS + "c_wash\tvol\t5\n",
    )
    assert not issues.has_errors(), issues


# --- species names ------------------------------------------------------

#: Seed species written in many ways: labels and indices, the `species`
#: block, molecule and component order, bond labels, compartments as
#: prefix and suffix, multi-compartment complexes, fixed species, and a
#: molecule without parentheses.
SPELLINGS_MODEL = """\
begin model
begin compartments
  ec 3 1
  mem 2 1 ec
  cyt 3 1 mem
end compartments
begin molecule types
  A(b,s~u~p,c)
  B(a,a2)
  C(x,x)
  L(r)
  R(l)
  X()
end molecule types
begin species
  A(s~u,b,c)@cyt 1
  S1: A(c,b!3,s~p)@cyt.B(a!3,a2)@cyt 2
  @cyt::C(x!1,x).B(a!1,a2) 3
  @cyt::$C(x,x) 4
  L(r!1)@ec.R(l!1)@mem 5
  7 R(l)@mem 6
  $L(r)@ec 7
  @cyt::X 8
end species
begin reaction rules
  A(b)@cyt + B(a)@cyt <-> A(b!1)@cyt.B(a!1)@cyt 1, 1
  L(r)@ec + R(l)@mem <-> L(r!1)@ec.R(l!1)@mem 1, 1
end reaction rules
end model
"""


def test_seed_species_are_named_as_in_the_network(tmp_path):
    """The species of the model are the seed species of the ``.net`` file
    of generate_network, by the names in that file."""
    result = run_bng(
        tmp_path,
        "m.bngl",
        SPELLINGS_MODEL + "generate_network({overwrite=>1})\n",
    )
    assert result.returncode == 0, result.stdout
    network = net_species(tmp_path / "m.net")
    seeds = {name for name, amount in network if amount != "0"}
    assert len(seeds) == 8
    assert len(network) > len(seeds)

    model = BnglModel(SPELLINGS_MODEL, model_id="m")
    species = {
        e.id
        for e in model._iter_entities()
        if e.category == EntityCategory.SPECIES
    }
    assert species == seeds
    assert all(model.is_state_variable(name) for name in seeds)
    assert not any(
        model.is_state_variable(name)
        for name, amount in network
        if amount == "0"
    )


def test_species_observable_gives_the_amount_of_complex_species(tmp_path):
    """The remedy the message gives, a ``Species`` observable whose
    pattern is the species name, has the species amount (CDAT) for
    multi-compartment complexes, symmetric dimers and fixed species too."""
    base = """\
begin model
begin compartments
  ec 3 1
  mem 2 1 ec
  cyt 3 1 mem
end compartments
begin molecule types
  B(a2)
  C(x,x)
  D(d)
  L(r)
  R(l)
end molecule types
begin seed species
  B(a2)@cyt 7
  @cyt::$C(x,x) 5
  L(r)@ec 8
  R(l)@mem 6
  D(d)@cyt 9
end seed species
begin observables
OBSERVABLES
end observables
begin reaction rules
  L(r)@ec + R(l)@mem <-> L(r!1)@ec.R(l!1)@mem 0.3, 0.1
  B(a2)@cyt + C(x)@cyt <-> B(a2!1)@cyt.C(x!1)@cyt 0.3, 0.1
  D(d)@cyt + D(d)@cyt <-> D(d!1)@cyt.D(d!1)@cyt 0.3, 0.1
end reaction rules
end model
generate_network({overwrite=>1})
"""
    result = run_bng(tmp_path, "g.bngl", base.replace("OBSERVABLES\n", ""))
    assert result.returncode == 0, result.stdout
    names = [name for name, _ in net_species(tmp_path / "g.net")]
    assert {
        "@mem::L(r!1)@ec.R(l!1)",
        "@cyt::D(d!1).D(d!1)",
        "@cyt::$C(x,x)",
        "@cyt::B(a2!1).B(a2!2).C(x!2,x!1)",
    } <= set(names)

    observables = "".join(
        f"  Species S{i} {name}\n" for i, name in enumerate(names, start=1)
    )
    result = run_bng(
        tmp_path,
        "s.bngl",
        base.replace("OBSERVABLES\n", observables)
        + 'simulate({method=>"ode",t_end=>3,n_steps=>6,print_CDAT=>1})\n',
    )
    assert result.returncode == 0, result.stdout
    assert [name for name, _ in net_species(tmp_path / "s.net")] == names
    gdat = np.loadtxt(tmp_path / "s.gdat")
    header = (tmp_path / "s.gdat").read_text().split("\n")[0].split()[1:]
    cdat = np.loadtxt(tmp_path / "s.cdat")
    for i in range(1, len(names) + 1):
        np.testing.assert_array_equal(
            gdat[:, header.index(f"S{i}")], cdat[:, i]
        )
        assert cdat[-1, i] > 0


#: MODEL with transport of A into the nucleus
NUCLEUS_MODEL = MODEL.replace("  cyt 3 1\n", "  cyt 3 1\n  nuc 3 1\n")
NUCLEUS_MODEL = NUCLEUS_MODEL.replace(
    "A(s~u)@cyt -> A(s~p)@cyt kp",
    "A(s~u)@cyt -> A(s~p)@cyt kp\n  A(b)@cyt -> A(b)@nuc kp",
)


def test_species_in_another_compartment_is_another_network_species(
    tmp_path,
):
    """Oracle for the next test: ``@nuc::A(b,s~u)`` is a species of the
    network distinct from the seed species ``@cyt::A(b,s~u)``."""
    result = run_bng(
        tmp_path,
        "m.bngl",
        NUCLEUS_MODEL + "generate_network({overwrite=>1})\n",
    )
    assert result.returncode == 0, result.stdout
    network = dict(net_species(tmp_path / "m.net"))
    assert network[SEED_A] == "A0"
    assert network["@nuc::A(b,s~u)"] == "0"


def test_hint_does_not_name_a_species_in_another_compartment(tmp_path):
    errors = task_errors(
        lint(
            tmp_path,
            model=NUCLEUS_MODEL,
            mapping_tsv=mapping(B_free=SEED_B, A_nuc="@nuc::A(b,s~u)"),
            conditions_tsv=CONDITIONS + "c_wash\tA_nuc\t0\n",
        ),
        "CheckBnglReferences",
    )
    assert len(errors) == 1
    assert SEED_A not in errors[0]
    assert "add it to the seed species with an amount of 0" in errors[0]


#: MODEL with a seed species `@cyt::A(b!1,s~p).B(a!1)`
COMPLEX_MODEL = MODEL.replace(
    "end seed species", "  A(b!1,s~p)@cyt.B(a!1)@cyt 3\nend seed species"
)


def test_bng_refuses_a_seed_species_twice(tmp_path):
    """Oracle for the next test: adding a seed species again, with other
    bond labels and an amount of 0, makes BNG2.pl abort."""
    result = run_bng(
        tmp_path,
        "m.bngl",
        COMPLEX_MODEL.replace(
            "end seed species",
            "  @cyt::A(b!2,s~p).B(a!2) 0\nend seed species",
        ),
    )
    assert result.returncode != 0
    assert "isomorphic to previously defined species" in result.stderr


def test_seed_species_with_other_bond_labels_gets_the_hint(tmp_path):
    errors = task_errors(
        lint(
            tmp_path,
            model=COMPLEX_MODEL,
            mapping_tsv=mapping(B_free=SEED_B, AB="@cyt::A(b!2,s~p).B(a!2)"),
            conditions_tsv=CONDITIONS + "c_wash\tAB\t0\n",
        ),
        "CheckBnglReferences",
    )
    assert len(errors) == 1
    assert (
        "BioNetGen names the seed species `@cyt::A(b!1,s~p).B(a!1)`"
        in (errors[0])
    )


#: MODEL with a seed species of a molecule without components
X_MODEL = MODEL.replace(
    "  B(a)\nend molecule types", "  B(a)\n  X()\nend molecule types"
)
X_MODEL = X_MODEL.replace("end seed species", "  X()@cyt 5\nend seed species")


@pytest.mark.parametrize("written", ["@cyt::X", "X@cyt", "@cyt::Y"])
def test_species_without_parentheses_is_checked(tmp_path, written):
    """BNG2.pl reads ``@cyt::X`` and ``X@cyt`` as ``@cyt::X()``, but
    species have to be named as BNG names them; ``Y`` is no molecule
    type."""
    issues = lint(
        tmp_path,
        model=X_MODEL,
        mapping_tsv=mapping(B_free=SEED_B, X_amt=written),
        conditions_tsv=CONDITIONS + "c_wash\tX_amt\t0\n",
    )
    assert task_errors(issues, "CheckBnglReferences")


def test_observable_of_a_species_without_parentheses_is_refused(tmp_path):
    issues = lint(
        tmp_path,
        model=X_MODEL,
        mapping_tsv=mapping(B_free=SEED_B, X_amt="@cyt::X"),
        conditions_tsv=CONDITIONS + "c_wash\tX_amt\t0\n",
        observables_tsv=OBSERVABLES + "obs_X\tX_amt\t1\tnormal\n",
        measurements_tsv=MEASUREMENTS + "obs_X\te1\t1\t3\n",
    )
    assert issues.has_errors()


def test_observable_of_a_species_with_parentheses_is_refused(tmp_path):
    """Control for the previous test."""
    issues = lint(
        tmp_path,
        model=X_MODEL,
        mapping_tsv=mapping(B_free=SEED_B, X_amt="@cyt::X()"),
        conditions_tsv=CONDITIONS + "c_wash\tX_amt\t0\n",
        observables_tsv=OBSERVABLES + "obs_X\tX_amt\t1\tnormal\n",
        measurements_tsv=MEASUREMENTS + "obs_X\te1\t1\t3\n",
    )
    assert task_errors(issues, "CheckBnglReferences")


# --- what data are compared to ------------------------------------------

PLACEHOLDER_OBSERVABLES = (
    "observableId\tobservableFormula\tobservablePlaceholders\t"
    "noiseFormula\tnoisePlaceholders\tnoiseDistribution\n"
    "obs_Ap\tscale * Ap\tscale\tsd\tsd\tnormal\n"
)
OVERRIDE_MEASUREMENTS = (
    "observableId\texperimentId\ttime\tmeasurement\t"
    "observableParameters\tnoiseParameters\n"
    "obs_Ap\te1\t1\t10\t1\tB_free\n"
    "obs_Ap\te1\t10\t20\tB_free\t1\n"
)


def test_species_alias_as_placeholder_override_is_refused(tmp_path):
    errors = task_errors(
        lint(
            tmp_path,
            observables_tsv=PLACEHOLDER_OBSERVABLES,
            measurements_tsv=OVERRIDE_MEASUREMENTS,
        ),
        "CheckBnglReferences",
    )
    lines = "\n".join(errors).splitlines()
    assert len(lines) == 2
    assert all(f"species `{SEED_B}` (as `B_free`)" in line for line in lines)
    assert "observableParameters" in lines[1]
    assert "noiseParameters" in lines[0]


def test_placeholder_overrides_are_read(tmp_path):
    """Guard for the previous test: the overrides are the species alias."""
    lint(
        tmp_path,
        observables_tsv=PLACEHOLDER_OBSERVABLES,
        measurements_tsv=OVERRIDE_MEASUREMENTS,
    )
    problem = v2.Problem.from_yaml(tmp_path / "problem.yaml")
    assert list(map(str, problem.measurements[0].noise_parameters)) == [
        "B_free"
    ]
    assert list(map(str, problem.measurements[1].observable_parameters)) == [
        "B_free"
    ]


def test_suggested_species_observable_is_valid(tmp_path):
    """Following the message (add the suggested observable to the model
    and refer to it) gives a valid problem."""
    observables = OBSERVABLES + "obs_B\tB_free\t1\tnormal\n"
    measurements = MEASUREMENTS + "obs_B\te1\t1\t3\n"
    errors = task_errors(
        lint(
            tmp_path,
            observables_tsv=observables,
            measurements_tsv=measurements,
        ),
        "CheckBnglReferences",
    )
    assert len(errors) == 1
    suggestion = errors[0].split("e.g., `")[1].split("`")[0]
    keyword, name, pattern = suggestion.split()
    assert (keyword, pattern) == ("Species", SEED_B)
    assert name != "B_free"
    assert f"refer to `{name}` instead" in errors[0]

    remedied = MODEL.replace(
        "end observables", f"  {suggestion}\nend observables"
    )
    issues = lint(
        tmp_path,
        model=remedied,
        observables_tsv=OBSERVABLES + f"obs_B\t{name}\t1\tnormal\n",
        measurements_tsv=measurements,
    )
    assert not issues.has_errors(), issues


# --- several models -----------------------------------------------------


def test_alias_of_a_seed_species_of_another_model_is_refused(tmp_path):
    """A seed species of m1 that only the rules produce in m2 is no valid
    condition target in an experiment of m2."""
    m2 = MODEL.replace("A(s~u,b)@cyt A0", "A(s~p,b)@cyt A0")
    issues = lint_models(
        tmp_path,
        {"m1": MODEL, "m2": m2},
        parameters_tsv=PARAMETERS,
        observables_tsv=(
            "observableId\tobservableFormula\tnoiseFormula\t"
            "noiseDistribution\nobs1\tAp\t1\tnormal\nobs2\tAp\t1\tnormal\n"
        ),
        measurements_tsv=(
            "modelId\tobservableId\texperimentId\ttime\tmeasurement\n"
            "m1\tobs1\te1\t1\t10\nm2\tobs2\te2\t1\t10\n"
        ),
        conditions_tsv="conditionId\ttargetId\ttargetValue\nc1\tA_u\t0\n",
        experiments_tsv=EXPERIMENTS.replace("c_wash", "c1")
        + "e2\t0\t\ne2\t5\tc1\n",
        mapping_tsv=mapping(A_u=SEED_A),
    )
    assert issues.has_errors()
    assert any(
        "Model `m2`" in message and "A_u" in message
        for message in task_errors(issues, "CheckValidConditionTargets")
    )


def pysb_problem(*models) -> v2.Problem:
    """A problem with a PySB model ``pm`` that maps a PySB species, plus
    ``models``."""
    pysb = pytest.importorskip("pysb")
    from petab.v2.models.pysb_model import PySBModel

    pysb_model = pysb.Model("pm", _export=False)
    monomer = pysb.Monomer("A", ["b", "s"], {"s": ["u", "p"]}, _export=False)
    pysb_model.add_component(monomer)
    pysb_model.add_component(pysb.Observable("Atot", monomer(), _export=False))
    problem = v2.Problem(
        models=[*models, PySBModel(model=pysb_model, model_id="pm")]
    )
    problem.add_mapping("A_u", "A(b=None, s='u')")
    problem.add_condition("c1", A_u=1)
    problem.add_observable("o_p", "Atot", noise_formula="1")
    problem.add_experiment("e_p", 0, "c1")
    problem.add_measurement(
        "o_p", experiment_id="e_p", time=1, measurement=1, model_id="pm"
    )
    for model in models:
        problem.add_observable(f"o_{model.model_id}", "Ap", noise_formula="1")
        problem.add_experiment(f"e_{model.model_id}", 0, "")
        problem.add_measurement(
            f"o_{model.model_id}",
            experiment_id=f"e_{model.model_id}",
            time=1,
            measurement=1,
            model_id=model.model_id,
        )
    return problem


def test_pysb_species_as_condition_target_is_valid():
    """Guard for the next test: without a BNGL model, the problem is
    valid."""
    problem = pysb_problem()
    assert problem.model.is_state_variable("A(b=None, s='u')")
    issues = problem.validate()
    assert not issues.has_errors(), issues


def test_pysb_species_in_a_problem_with_a_bngl_model():
    issues = pysb_problem(BnglModel(MODEL, model_id="bm")).validate()
    assert not issues.has_errors(), issues
