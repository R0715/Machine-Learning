"""Small dense-regression binding for the official LightGBM wheel's C API."""

import ctypes as ct
import importlib.util
from pathlib import Path

import numpy as np


def load_library():
    spec = importlib.util.find_spec('lightgbm')
    if spec is None:
        raise ImportError('Install the official lightgbm==4.6.0 wheel first.')
    root = Path(spec.origin).parent
    for name in ('bin/lib_lightgbm.dll', 'lib/lib_lightgbm.so', 'lib/lib_lightgbm.dylib'):
        library = root / name
        if library.is_file():
            return ct.CDLL(str(library))
    raise FileNotFoundError(f'LightGBM native library missing in {root}')


LIB = load_library()
LIB.LGBM_GetLastError.restype = ct.c_char_p


def call(operation, *args):
    if getattr(LIB, f'LGBM_{operation}')(*args) != 0:
        raise RuntimeError(LIB.LGBM_GetLastError().decode('utf-8', errors='replace'))


class Booster:
    @classmethod
    def load(cls, path):
        model = cls.__new__(cls)
        model.dataset = ct.c_void_p()
        model.validation = ct.c_void_p()
        model.handle = ct.c_void_p()
        rounds = ct.c_int()
        try:
            call('BoosterLoadModelFromString', path.read_bytes(), ct.byref(rounds), ct.byref(model.handle))
        except BaseException:
            model.close()
            raise
        model.rounds = rounds.value
        return model

    def __init__(self, x, y, weights, params, rounds, validation=None, patience=50):
        self.dataset = ct.c_void_p()
        self.validation = ct.c_void_p()
        self.handle = ct.c_void_p()
        if validation is not None:
            params = params | {'metric': 'rmse'}
        parameters = ' '.join(f'{key}={value}' for key, value in params.items()).encode()
        x = np.ascontiguousarray(x, dtype=np.float64)
        try:
            call('DatasetCreateFromMat', x.ctypes.data_as(ct.c_void_p), 1, len(x), x.shape[1],
                 1, parameters, None, ct.byref(self.dataset))
            self.set_field(b'label', y)
            if weights is not None:
                self.set_field(b'weight', weights)
            call('BoosterCreate', self.dataset, parameters, ct.byref(self.handle))
            if validation is not None:
                valid_x, valid_y, valid_weights = validation
                valid_x = np.ascontiguousarray(valid_x, dtype=np.float64)
                call('DatasetCreateFromMat', valid_x.ctypes.data_as(ct.c_void_p), 1, len(valid_x), valid_x.shape[1],
                     1, parameters, self.dataset, ct.byref(self.validation))
                self.set_field(b'label', valid_y, self.validation)
                if valid_weights is not None:
                    self.set_field(b'weight', valid_weights, self.validation)
                call('BoosterAddValidData', self.handle, self.validation)
            finished = ct.c_int()
            best_error, best_step = float('inf'), 1
            for step in range(1, rounds + 1):
                call('BoosterUpdateOneIter', self.handle, ct.byref(finished))
                if validation is not None:
                    size, metric = ct.c_int(), ct.c_double()
                    call('BoosterGetEval', self.handle, 1, ct.byref(size), ct.byref(metric))
                    if metric.value < best_error:
                        best_error, best_step = metric.value, step
                    if step - best_step >= patience:
                        break
                if finished.value:
                    break
            actual = ct.c_int()
            call('BoosterGetCurrentIteration', self.handle, ct.byref(actual))
            self.rounds = min(best_step, actual.value) if validation is not None else actual.value
        except BaseException:
            self.close()
            raise

    def set_field(self, name, values, dataset=None):
        vector = np.ascontiguousarray(values, dtype=np.float32)
        call('DatasetSetField', self.dataset if dataset is None else dataset, name,
             vector.ctypes.data_as(ct.c_void_p), len(vector), 0)

    def predict(self, x, rounds=-1):
        x = np.ascontiguousarray(x, dtype=np.float64)
        result = np.empty(len(x), dtype=np.float64)
        length = ct.c_int64()
        call('BoosterPredictForMat', self.handle, x.ctypes.data_as(ct.c_void_p), 1,
             len(x), x.shape[1], 1, 0, 0, self.rounds if rounds == -1 else rounds, b'num_threads=1', ct.byref(length),
             result.ctypes.data_as(ct.POINTER(ct.c_double)))
        if length.value != len(x) or not np.isfinite(result).all():
            raise ValueError('Invalid LightGBM predictions')
        return result

    def save(self, path):
        # Let Python handle Windows Unicode paths. The C API writes into memory.
        length = ct.c_int64()
        buffer = ct.create_string_buffer(65536)
        call('BoosterSaveModelToString', self.handle, 0, self.rounds, 0, ct.c_int64(len(buffer)),
             ct.byref(length), buffer)
        if length.value > len(buffer):
            buffer = ct.create_string_buffer(length.value)
            call('BoosterSaveModelToString', self.handle, 0, self.rounds, 0, ct.c_int64(len(buffer)),
                 ct.byref(length), buffer)
        path.write_bytes(buffer.value)

    def close(self):
        if self.handle:
            call('BoosterFree', self.handle)
            self.handle = ct.c_void_p()
        if self.validation:
            call('DatasetFree', self.validation)
            self.validation = ct.c_void_p()
        if self.dataset:
            call('DatasetFree', self.dataset)
            self.dataset = ct.c_void_p()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
