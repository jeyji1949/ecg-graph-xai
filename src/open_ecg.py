import h5py

with h5py.File("data/raw/exams_part0.hdf5", "r") as file:
    for name in file.keys():
        print(name, file[name].shape, file[name].dtype)