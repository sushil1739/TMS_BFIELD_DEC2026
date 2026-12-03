"""Synthetic validation for the experimental 10-node tetrahedral interpolator."""

import numpy as np
import pytest

from tms_mapper.finite_element import (
    EDGES,
    INSIDE,
    OUTSIDE,
    SHARED_CONFLICT,
    SHARED_CONSISTENT,
    Elements,
    read_elements,
    sample_field,
)


def make_element(vertices, field):
    vertices = np.asarray(vertices, dtype=float)
    edge_xyz = 0.5 * (
        vertices[EDGES[:, 0]] + vertices[EDGES[:, 1]]
    )
    jac = np.column_stack([vertices[i] - vertices[0] for i in (1, 2, 3)])
    return Elements(
        vertices[None],
        field(vertices)[None],
        field(edge_xyz)[None],
        np.linalg.inv(jac)[None],
    )


V = np.array([
    [0., 0., 0.],
    [10., 0., 0.],
    [0., 10., 0.],
    [0., 0., 10.],
])


def polynomial(xyz):
    x, y, z = np.moveaxis(np.asarray(xyz), -1, 0)
    return np.column_stack((
        0.3 + 0.01 * x + 0.0001 * y * z,
        -1.2 + 0.003 * y * y + 0.002 * x * z,
        0.03 * z - 0.001 * x * y,
    ))


def test_all_ten_nodes_reproduced_exactly():
    e = make_element(V, polynomial)
    points = np.concatenate([
        V, 0.5 * (V[EDGES[:, 0]] + V[EDGES[:, 1]])
    ])
    result = sample_field(e, points)
    np.testing.assert_array_equal(result.status, INSIDE)
    np.testing.assert_allclose(result.B_t, polynomial(points), atol=1e-12)


def test_quadratic_field_inside_and_outside():
    e = make_element(V, polynomial)
    inside = np.array([[1., 2., 3.], [2.5, 2.5, 2.5]])
    outside = np.array([[10., 10., 10.]])
    result = sample_field(e, np.vstack((inside, outside)))
    np.testing.assert_array_equal(result.status, [INSIDE, INSIDE, OUTSIDE])
    np.testing.assert_allclose(result.B_t[:2], polynomial(inside), atol=1e-12)
    assert np.isnan(result.B_t[2]).all()


def test_shared_face_equal_fields():
    second = V.copy()
    second[3] = [0., 0., -10.]
    one = make_element(V, polynomial)
    two = make_element(second, polynomial)
    combined = Elements(
        np.concatenate((one.vertices_mm, two.vertices_mm)),
        np.concatenate((one.vertex_B_t, two.vertex_B_t)),
        np.concatenate((one.edge_B_t, two.edge_B_t)),
        np.concatenate((one.inverse_jacobians, two.inverse_jacobians)),
    )
    q = np.array([[2., 3., 0.]])
    result = sample_field(combined, q)
    assert result.status[0] == SHARED_CONSISTENT
    assert result.matching_elements[0] == 2
    np.testing.assert_allclose(result.B_t[0], polynomial(q)[0], atol=1e-12)


def test_shared_face_disagreement_is_not_averaged():
    second = V.copy()
    second[3] = [0., 0., -10.]
    one = make_element(V, polynomial)
    two = make_element(second, lambda x: polynomial(x) + np.array([0., 0.2, 0.]))
    combined = Elements(
        np.concatenate((one.vertices_mm, two.vertices_mm)),
        np.concatenate((one.vertex_B_t, two.vertex_B_t)),
        np.concatenate((one.edge_B_t, two.edge_B_t)),
        np.concatenate((one.inverse_jacobians, two.inverse_jacobians)),
    )
    result = sample_field(combined, np.array([[2., 3., 0.]]))
    assert result.status[0] == SHARED_CONFLICT
    assert np.isnan(result.B_t[0]).all()
    assert result.maximum_disagreement_t[0] == pytest.approx(0.2)


def test_fld_parser_assigns_edges_by_geometry(tmp_path):
    midpoint = 0.5 * (V[EDGES[:, 0]] + V[EDGES[:, 1]])
    coords = np.vstack((V, midpoint))
    values = polynomial(coords)
    # Deliberately mix vertex and edge rows into source's ten-record order.
    records = np.zeros((10, 6))
    records[[0, 4, 7, 9]] = np.column_stack((V / 1000., values[:4]))
    records[[1, 2, 3, 5, 6, 8]] = np.column_stack(
        (midpoint[[5, 3, 0, 4, 1, 2]] / 1000., values[4:][[5, 3, 0, 4, 1, 2]])
    )
    path = tmp_path / "Plate1_15.fld"
    with path.open("w") as f:
        f.write('Vector data "test"\nNumElems 1\n')
        np.savetxt(f, records, fmt="%.15g")
    result = read_elements(path)
    np.testing.assert_allclose(result.vertices_mm[0], V)
    np.testing.assert_allclose(result.edge_B_t[0], values[4:])
    q = np.array([[1., 2., 3.]])
    np.testing.assert_allclose(sample_field(result, q).B_t, polynomial(q), atol=1e-10)


def test_invalid_shape_raises(tmp_path):
    path = tmp_path / "bad.fld"
    path.write_text('Vector data "test"\nNumElems 2\n1 2 3 4 5 6\n')
    with pytest.raises(ValueError, match="numeric rows"):
        read_elements(path)
