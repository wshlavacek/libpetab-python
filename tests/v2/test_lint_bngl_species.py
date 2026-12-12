"""Tests for :class:`petab.v2.lint.CheckBnglReferences`.

The species names expected here are the names BioNetGen 2.9.5 wrote for
``MODEL`` in the ``.net`` file of ``generate_network``, copied from that
file, not computed by the code under test.
"""

import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from petab import v2
from petab._models.bngl_model import BnglModel, _locate_bng2, _species_key
from petab.v2.lint import CheckBnglReferences

pytestmark = pytest.mark.skipif(
    _locate_bng2() is None, reason="BNG2.pl not available"
)

MODEL = """\
begin model
begin parameters
  kp 0.5
  ku 0.1
  A0 100
  B0 50
end parameters
begin compartments
  cyt 3 1
end compartments
begin molecule types
  A(b,s~u~p)
  B(a)
end molecule types
begin seed species
  A(s~u,b)@cyt A0
  $B(a)@cyt B0
end seed species
begin observables
  Molecules Ap A(s~p)
end observables
begin reaction rules
  A(s~u)@cyt -> A(s~p)@cyt kp
  A(s~p)@cyt -> A(s~u)@cyt ku
  A(b)@cyt + B(a)@cyt <-> A(b!1)@cyt.B(a!1)@cyt kp, ku
end reaction rules
end model
"""

#: The species of MODEL's network, as BNG2.pl 2.9.5 names them in the
#: .net file, in the .net file's order.
NETWORK_SPECIES = [
    "@cyt::A(b,s~u)",
    "@cyt::$B(a)",
    "@cyt::A(b,s~p)",
    "@cyt::A(b!1,s~u).B(a!1)",
    "@cyt::A(b!1,s~p).B(a!1)",
]
SEED_A, SEED_B, RULE_MADE = NETWORK_SPECIES[:3]

PARAMETERS = (
    "parameterId\testimate\tlowerBound\tupperBound\tnominalValue\n"
    "kp\ttrue\t0.01\t10\t\nku\ttrue\t0.01\t10\t\n"
)
OBSERVABLES = (
    "observableId\tobservableFormula\tnoiseFormula\tnoiseDistribution\n"
    "obs_Ap\tAp\t1\tnormal\n"
)
MEASUREMENTS = (
    "observableId\texperimentId\ttime\tmeasurement\n"
    "obs_Ap\te1\t1\t10\nobs_Ap\te1\t10\t20\n"
)
# a wash: the amount of free B is set to 0 at t = 5
CONDITIONS = "conditionId\ttargetId\ttargetValue\nc_wash\tB_free\t0\n"
EXPERIMENTS = "experimentId\ttime\tconditionId\ne1\t0\t\ne1\t5\tc_wash\n"


def mapping(**aliases: str) -> str:
    return "petabEntityId\tmodelEntityId\n" + "".join(
        f"{alias}\t{species}\n" for alias, species in aliases.items()
    )


def lint(tmp_path: Path, model: str = MODEL, **tables: str):
    """Write a problem with the given tables and return its issues."""
    files = {
        "parameters.tsv": PARAMETERS,
        "observables.tsv": OBSERVABLES,
        "measurements.tsv": MEASUREMENTS,
        "conditions.tsv": CONDITIONS,
        "experiments.tsv": EXPERIMENTS,
        "mapping.tsv": mapping(B_free=SEED_B),
        "m.bngl": model,
    } | {name.replace("_", ".", 1): text for name, text in tables.items()}
    for name, text in files.items():
        (tmp_path / name).write_text(text)
    (tmp_path / "problem.yaml").write_text(
        "format_version: 2.0.0\n"
        "parameter_files: [parameters.tsv]\n"
        "observable_files: [observables.tsv]\n"
        "measurement_files: [measurements.tsv]\n"
        "condition_files: [conditions.tsv]\n"
        "experiment_files: [experiments.tsv]\n"
        "mapping_files: [mapping.tsv]\n"
        "model_files:\n  m:\n    location: m.bngl\n    language: bngl\n"
    )
    return v2.Problem.from_yaml(tmp_path / "problem.yaml").validate()


def species_errors(issues) -> list[str]:
    return [i.message for i in issues if i.task == "CheckBnglReferences"]


def test_seed_species_as_condition_target_is_valid(tmp_path):
    issues = lint(tmp_path)
    assert not issues.has_errors(), issues


@pytest.mark.parametrize(
    "written, bng_name",
    [
        # components in another order, compartment as a suffix
        ("A(s~u,b)@cyt", SEED_A),
        ("@cyt::A(s~u,b)", SEED_A),
        # the `$` of a fixed species before the compartment, or missing
        ("$@cyt::B(a)", SEED_B),
        ("@cyt::B(a)", SEED_B),
        ("$B(a)@cyt", SEED_B),
    ],
)
def test_seed_species_not_named_as_bng_names_it(tmp_path, written, bng_name):
    errors = species_errors(
        lint(tmp_path, mapping_tsv=mapping(B_free=written))
    )
    assert len(errors) == 1
    assert f"`{written}`" in errors[0]
    assert f"BioNetGen names the seed species `{bng_name}`" in errors[0]


def test_species_only_the_rules_produce_is_refused(tmp_path):
    """A species of the generated network that is not a seed species is
    refused, and the remedy the message gives makes it valid."""
    tables = {
        "mapping_tsv": mapping(B_free=SEED_B, A_p=RULE_MADE),
        "conditions_tsv": CONDITIONS + "c_wash\tA_p\t0\n",
    }
    errors = species_errors(lint(tmp_path, **tables))
    assert len(errors) == 1
    assert f"maps `A_p` to `{RULE_MADE}`, which is not" in errors[0]
    assert "add it to the seed species with an amount of 0" in errors[0]

    # The remedy: the seed species gets the name the network has.
    remedied = MODEL.replace(
        "end seed species", "  A(s~p,b)@cyt 0\nend seed species"
    )
    issues = lint(tmp_path, model=remedied, **tables)
    assert not issues.has_errors(), issues


def test_unknown_species_is_refused_without_a_suggestion(tmp_path):
    errors = species_errors(lint(tmp_path, mapping_tsv=mapping(B_free="B(x)")))
    assert len(errors) == 1
    assert "`B(x)`, which is not a seed species" in errors[0]
    assert "BioNetGen names" not in errors[0]


@pytest.mark.parametrize(
    "observables",
    [
        OBSERVABLES + "obs_B\tB_free\t1\tnormal\n",
        (
            "observableId\tobservableFormula\tnoiseFormula\t"
            "noiseDistribution\nobs_Ap\tAp\t0.1 * B_free\tnormal\n"
        ),
    ],
    ids=["observableFormula", "noiseFormula"],
)
def test_data_are_not_compared_to_species(tmp_path, observables):
    measurements = MEASUREMENTS + "obs_B\te1\t1\t3\n" * (
        "obs_B" in observables
    )
    errors = species_errors(
        lint(
            tmp_path,
            observables_tsv=observables,
            measurements_tsv=measurements,
        )
    )
    assert len(errors) == 1
    assert f"refers to the species `{SEED_B}` (as `B_free`)" in errors[0]
    assert f"`Species B_free_amount {SEED_B}`" in errors[0]


def test_species_observable_gives_the_species_amount(tmp_path):
    """The remedy for comparing data to a species: a ``Species``
    observable whose pattern is the species name has the same values as
    the species amount in BNG2.pl's CDAT output."""
    perl = shutil.which("perl")
    observables = "".join(
        f"  Species S{i} {name}\n"
        for i, name in enumerate(NETWORK_SPECIES, start=1)
    )
    (tmp_path / "m.bngl").write_text(
        MODEL.replace("end observables", observables + "end observables")
        + "generate_network({overwrite=>1})\n"
        'simulate({method=>"ode",t_end=>5,n_steps=>5,print_CDAT=>1})\n'
    )
    subprocess.run(  # noqa: S603
        [perl, _locate_bng2(), "m.bngl"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    gdat = np.loadtxt(tmp_path / "m.gdat")
    header = (tmp_path / "m.gdat").read_text().split("\n")[0].split()[1:]
    cdat = np.loadtxt(tmp_path / "m.cdat")
    for i in range(1, len(NETWORK_SPECIES) + 1):
        np.testing.assert_array_equal(
            gdat[:, header.index(f"S{i}")], cdat[:, i]
        )
        assert cdat[:, i].max() > 0


#: Molecule types and compartments for the species of the next test.
KEY_MODEL = """\
begin model
begin compartments
  ec 3 1
  mem 2 1 ec
  cyt 3 1 mem
end compartments
begin molecule types
  A(b,c,s~u~p)
  B(a)
  C(x,x)
  L(r)
  R(l)
end molecule types
begin seed species
SEEDS
end seed species
end model
"""


@pytest.mark.parametrize(
    "first, second",
    [
        ("@cyt::A(b!1,c,s~p).B(a!1)", "B(a!7)@cyt.A(s~p,c,b!7)@cyt"),
        ("@mem::L(r!1)@ec.R(l!1)", "L(r!1)@ec.R(l!1)@mem"),
        (
            "@cyt::C(x!1,x!2).B(a!1).B(a!2)",
            "B(a!2)@cyt.C(x!2,x!1)@cyt.B(a!1)@cyt",
        ),
        ("@cyt::$C(x,x)", "C(x,x)@cyt"),
        ("@cyt::A(b,c,s~u)", "@ec::A(b,c,s~u)"),
        ("@cyt::A(b!1,c,s~u).B(a!1)", "@cyt::A(b,c!1,s~u).B(a!1)"),
        ("@cyt::A(b!1,c,s~u).B(a!1)", "@cyt::A(b!1,c,s~p).B(a!1)"),
        (
            "@cyt::A(b!1,c!2,s~u).B(a!1).B(a!2)",
            "B(a!1)@cyt.B(a!2)@cyt.A(c!1,b!2,s~u)@cyt",
        ),
        (
            "@cyt::A(b!1,c!2,s~u).B(a!1).C(x!2,x)",
            "@cyt::A(b!2,c!1,s~u).B(a!1).C(x!2,x)",
        ),
    ],
)
def test_species_key_agrees_with_bng(tmp_path, first, second):
    """The hint's species key is equal for two names exactly if BNG2.pl
    refuses them as two seed species of one model, because they are the
    same species."""
    (tmp_path / "m.bngl").write_text(
        KEY_MODEL.replace("SEEDS", f"  {first} 1\n  {second} 0")
    )
    result = subprocess.run(  # noqa: S603
        [shutil.which("perl"), _locate_bng2(), "m.bngl"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    same_for_bng = "isomorphic to previously defined species" in (
        result.stdout + result.stderr
    )
    assert same_for_bng or result.returncode == 0, result.stdout
    assert None not in (_species_key(first), _species_key(second))
    assert (_species_key(first) == _species_key(second)) == same_for_bng


def test_aliased_bngl_parameter_is_no_species(tmp_path):
    """A BNGL parameter whose name PEtab reserves is mapped to a PEtab ID.
    That name is not a valid PEtab ID either, but it is no species."""
    model = MODEL.replace("end parameters", "  inf 1\nend parameters")
    issues = lint(
        tmp_path,
        model=model,
        mapping_tsv=mapping(B_free=SEED_B, inf_="inf"),
        conditions_tsv=CONDITIONS + "c_wash\tinf_\t2\n",
    )
    assert not species_errors(issues), issues


def test_neural_network_entity_is_no_species():
    """With the SciML extension, a mapping to an entity of a neural network
    is no species reference."""
    pytest.importorskip("petab_sciml")
    problem = v2.Problem(models=[BnglModel(MODEL, model_id="m")])
    problem.add_mapping("B_free", SEED_B)
    problem.add_mapping("net_input", "net1.inputs[0]")
    task = CheckBnglReferences()
    issue = task.run(problem)
    assert issue is not None
    assert "`net1.inputs[0]`, which is not a seed species" in issue.message

    problem.extensions.sciml = SimpleNamespace()
    assert task.run(problem) is None
