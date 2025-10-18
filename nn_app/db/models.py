from nn_app.db.database import Base
from sqlalchemy import Integer, String, Text, DateTime, ForeignKey, Enum, Boolean
from sqlalchemy.orm import Mapped, mapped_column, relationship


class Cifar100(Base):
    __tablename__ = "cifar100"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    image: Mapped[str] = mapped_column(String)
    label: Mapped[str] = mapped_column(String)


class Fashion(Base):
    __tablename__ = "fashion_mnist"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    image: Mapped[str] = mapped_column(String)
    label: Mapped[str] = mapped_column(String)


class MNIST(Base):
    __tablename__ = "mnist"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    image: Mapped[str] = mapped_column(String)
    label: Mapped[str] = mapped_column(String)


class GTZAN(Base):
    __tablename__ = "gtzan"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    audio: Mapped[str] = mapped_column(String)
    label: Mapped[str] = mapped_column(String)


class Speech(Base):
    __tablename__ = "speech"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    audio: Mapped[str] = mapped_column(String)
    label: Mapped[str] = mapped_column(String)


class Urban(Base):
    __tablename__ = "urban"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    audio: Mapped[str] = mapped_column(String)
    label: Mapped[str] = mapped_column(String)


class News(Base):
    __tablename__ = "news"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    text: Mapped[str] = mapped_column(String)
    label: Mapped[str] = mapped_column(String)

