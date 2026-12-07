from janelia.load import templates_for, rel_dir, h5j_key, choose_folder


def test_spaces():
    assert templates_for('JRC2018_FEMALE_20x_HR') == ('JRC2018F', 'JRC2018U')
    assert templates_for('JRC2018_VNC_MALE_40x_DS') == ('JRCVNC2018M', 'JRCVNC2018U')
    assert templates_for('JRC2018_Unisex_20x_HR') == ('JRC2018U', 'JRC2018U')
    assert templates_for('JFRC2010_20x') == ('JFRC2', 'JRC2018U')
    assert templates_for('FemaleVNCSymmetric2017_20x') == ('COURT2018', 'JRCVNC2018U')
    for bad in ('JFRC2010_63x', 'JFRC2010', 'FemaleVNCSymmetric2017_63x', 'primary', '', None):
        assert templates_for(bad) is None


def test_folders():
    assert rel_dir('http://www.virtualflybrain.org/data/VFB/i/0010/13n5/VFB_00101567/') == 'VFB/i/0010/13n5/VFB_00101567'
    assert rel_dir('http://www.virtualflybrain.org/data/VFB/t/001/') is None
    assert rel_dir('http://www.virtualflybrain.org/data/VFB/i/0010/13n5/VFB_00101567/../x/') is None
    assert h5j_key('Janelia-20x-Brain-2475746072908005474-20171117_19_A1-REG_JRC2018_FEMALE_20x_HR') == '20x-Brain-2475746072908005474'
    regs = {'VFB_00101567': [('a', None), ('b', 'Missing Image')]}
    assert choose_folder(regs, 'VFB_00101567') == ('b', None)
    assert choose_folder(regs, 'VFB_00200000')[0] is None


def test_patched_info_uses_plan_templates():
    import types
    import numpy as np
    from janelia.load import patch_h5j_info
    infos = {'a': 'JFRC2010_20x', 'b': 'JRC2018_FEMALE_20x_HR', 'c': 'primary', 'd': 'FemaleVNCSymmetric2017_20x'}
    fake = types.SimpleNamespace(read_h5j_info=lambda path: {
        'alignment_space': infos[path], 'voxel_size': np.array([0.62, 0.62, 0.62]),
        'source_template': 'JRC2018U', 'target_template': 'JRC2018U'})
    patch_h5j_info(fake)
    a = fake.read_h5j_info('a')
    assert (a['source_template'], a['target_template']) == ('JFRC2', 'JRC2018U')
    assert list(a['voxel_size']) == [0.622088] * 3
    b = fake.read_h5j_info('b')
    assert (b['source_template'], list(b['voxel_size'])) == ('JRC2018F', [0.62] * 3)
    try:
        fake.read_h5j_info('c')
        assert False
    except ValueError:
        pass
    d = fake.read_h5j_info('d')
    assert (d['source_template'], d['target_template']) == ('COURT2018', 'JRCVNC2018U')
    assert list(d['voxel_size']) == [0.4612588, 0.4612588, 0.7]


def test_voxel_size_checked_against_the_template():
    import pytest
    from janelia.load import calibrated_voxel
    ok = [('JRC2018F', (1210, 563, 182), (0.5189161, 0.5189161, 1.0)), ('JRC2018F', (1427, 664, 413), (0.44, 0.44, 0.44)),
          ('JRC2018F', (1652, 768, 478), (0.38, 0.38, 0.38)), ('JRC2018F', (3333, 1550, 478), (0.188268, 0.188268, 0.38)),
          ('JRC2018F', (1010, 470, 182), (0.6214809, 0.6214809, 1.0)), ('JRC2018M', (1143, 545, 181), (0.5189161, 0.5189161, 1.0)),
          ('JRC2018M', (1143, 545, 208), (0.5189161, 0.5189161, 1.0)), ('JRC2018M', (1348, 642, 472), (0.44, 0.44, 0.44)),
          ('JRC2018M', (3150, 1500, 476), (0.188268, 0.188268, 0.38)), ('JRCVNC2018F', (573, 1164, 205), (0.461122, 0.461122, 0.7)),
          ('JRCVNC2018M', (572, 1164, 229), (0.461122, 0.461122, 0.7)), ('JRCVNC2018M', (1401, 2851, 422), (0.1882689, 0.1882689, 0.38))]
    for source, dims, voxel in ok:                       # every grid seen in the Nov 2026 loads keeps its own voxel size
        assert calibrated_voxel(source, dims, voxel) == (list(voxel), None), (source, dims)
        assert calibrated_voxel(source, dims, voxel, image_size=dims) == (list(voxel), None), (source, dims)
    # the fault, as the file states it: voxel_size and image_size of the full 63x image, a 40x_DS-sized stack inside
    voxel, note = calibrated_voxel('JRCVNC2018M', (572, 1164, 229), (0.1882689, 0.1882689, 0.38), image_size=(1401.0, 2851.0, 422.0))
    assert [round(v, 3) for v in voxel] == [0.461, 0.461, 0.7] and 'image_size 1401x2851x422' in note
    # the same stack with no image_size attribute: caught by the template's size instead
    voxel, note = calibrated_voxel('JRCVNC2018M', (572, 1164, 229), (0.1882689, 0.1882689, 0.38))
    assert [round(v, 3) for v in voxel] == [0.461, 0.461, 0.7] and 'does not fit JRCVNC2018M' in note
    with pytest.raises(ValueError):                      # nothing fits: refuse
        calibrated_voxel('JRCVNC2018M', (512, 1024, 220), (0.52, 0.52, 1.0))
    assert calibrated_voxel('JFRC2', (1024, 512, 218), (0.622088,) * 3)[1] is None     # older spaces: SOURCE_VOXEL, unchecked


def test_patched_info_corrects_a_mislabelled_stack():
    import types
    import numpy as np
    from janelia.load import patch_h5j_info
    fake = types.SimpleNamespace(read_h5j_info=lambda path: {
        'alignment_space': 'JRC2018_VNC_MALE_63x', 'voxel_size': np.array([0.1882689, 0.1882689, 0.38]),
        'source_template': 'JRCVNC2018M', 'target_template': 'JRCVNC2018U', 'width': 572, 'height': 1164, 'frames': 229})
    patch_h5j_info(fake)
    info = fake.read_h5j_info('no-such-file.h5j')        # no image_size to read: the template check still corrects it
    assert [round(v, 3) for v in info['voxel_size']] == [0.461, 0.461, 0.7] and 'voxel_note' in info
