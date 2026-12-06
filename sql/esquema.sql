-- Esquema nuevo: no modifica ni elimina la base histórica de cuatro clases.
CREATE DATABASE IF NOT EXISTS clasificador_requisitos_v2
    CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE clasificador_requisitos_v2;

CREATE TABLE IF NOT EXISTS clasificaciones (
    id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
    consulta CHAR(36) NOT NULL,
    texto VARCHAR(1000) NOT NULL,
    modelo VARCHAR(40) NOT NULL,
    configuracion VARCHAR(8) NOT NULL,
    categoria ENUM('funcional','seguridad','rendimiento','usabilidad','escalabilidad') NOT NULL,
    probabilidad DECIMAL(7,6) NOT NULL,
    probabilidades JSON NOT NULL,
    fecha TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE KEY uq_consulta_modelo (consulta, modelo)
) ENGINE=InnoDB;
