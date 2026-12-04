"""Uygulama genelinde kullanılan hata tipleri.

UI katmanı yalnızca bu hataları kullanıcıya doğrudan gösterir; diğer
hatalar beklenmeyen durum olarak ele alınır.
"""


class MLMasterError(Exception):
    """Kullanıcıya gösterilebilecek tüm hataların temel sınıfı."""


class ValidationError(MLMasterError):
    """Eksik veya hatalı kullanıcı girdisi."""


class DataNotLoadedError(MLMasterError):
    def __init__(self, message: str = "Önce bir veri seti yükleyin."):
        super().__init__(message)


class OperationError(MLMasterError):
    """Bir işlem verinin durumu nedeniyle uygulanamadı."""
